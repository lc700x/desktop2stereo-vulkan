"""MIGraphX weight-only INT4 and MXFP4 graph preparation.

MIGraphX exposes INT8 and FP8 quantization through its Python API, while
INT4 and MXFP4 are consumed as ONNX weight-storage formats.  These paths are
weight-only: activations and sensitive attention math remain floating point,
and the graph boundary stays unchanged.  Runtime capability probes are
fail-closed because some GPU targets parse an FP4 graph successfully but lower
the quantize/dequantize pair as an identity operation.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .precision import PrecisionMode

LowBitPrecision = Literal["int4", "mxfp4"]
LOWBIT_PRECISIONS: tuple[LowBitPrecision, ...] = ("int4", "mxfp4")
BLOCK_SIZE = 32
INT4_MAX = 7.0
PROBE_MINQUANT_DIFF = 1.0e-5


class LowBitQuantizationUnavailableError(RuntimeError):
    """Raised when an AMD low-bit weight format cannot be prepared."""


@dataclass(frozen=True)
class _WeightCandidate:
    node: Any
    input_index: int
    initializer: Any
    reduction_axis: int
    kind: Literal["matmul", "gemm", "conv"]


def _node_attribute(node: Any, name: str, default: int = 0) -> int:
    for attribute in node.attribute:
        if attribute.name == name:
            return int(attribute.i)
    return int(default)


def _weight_candidates(model: Any) -> list[_WeightCandidate]:
    try:
        from onnx import TensorProto
    except Exception as exc:
        raise LowBitQuantizationUnavailableError(
            f"ONNX is unavailable: {type(exc).__name__}: {exc}"
        ) from exc

    supported_types = {
        int(TensorProto.FLOAT),
        int(TensorProto.FLOAT16),
        int(TensorProto.BFLOAT16),
    }
    initializers = {initializer.name: initializer for initializer in model.graph.initializer}
    candidates: list[_WeightCandidate] = []
    for node in model.graph.node:
        if node.op_type == "MatMul" and len(node.input) >= 2:
            weight = initializers.get(node.input[1])
            if weight is not None and len(weight.dims) == 2 and int(weight.data_type) in supported_types:
                candidates.append(_WeightCandidate(node, 1, weight, 0, "matmul"))
        elif node.op_type == "Gemm" and len(node.input) >= 2:
            weight = initializers.get(node.input[1])
            if weight is not None and len(weight.dims) == 2 and int(weight.data_type) in supported_types:
                axis = 1 if _node_attribute(node, "transB") else 0
                candidates.append(_WeightCandidate(node, 1, weight, axis, "gemm"))
        elif node.op_type == "Conv" and len(node.input) >= 2:
            weight = initializers.get(node.input[1])
            if weight is not None and len(weight.dims) == 4 and int(weight.data_type) in supported_types:
                candidates.append(_WeightCandidate(node, 1, weight, 1, "conv"))
    return candidates


def _selected_weight_candidates(candidates: list[_WeightCandidate]) -> list[_WeightCandidate]:
    """Select low-risk transformer feed-forward weights.

    Four-bit weight-only quantization compounds badly through attention and
    convolutional depth heads. Prefer MLP/FFN projections and fall back to
    MatMul/Gemm weights for models without those names; leave every Conv weight
    in floating point.
    """

    dense = [candidate for candidate in candidates if candidate.kind in {"matmul", "gemm"}]
    preferred_tokens = ("mlp", "ffn", "feed_forward", "feedforward", "fc1", "fc2", "linear1", "linear2")
    preferred = [
        candidate
        for candidate in dense
        if any(
            token in str(candidate.node.name or "").casefold()
            or token in str(candidate.initializer.name or "").casefold()
            for token in preferred_tokens
        )
    ]
    return preferred or dense


def _unique_name(model: Any, base: str) -> str:
    names = {
        item.name
        for item in (*model.graph.initializer, *model.graph.input, *model.graph.output)
    }
    names.update(value for node in model.graph.node for value in node.output)
    if base not in names:
        return base
    index = 1
    while f"{base}_{index}" in names:
        index += 1
    return f"{base}_{index}"


def _scale_dtype(initializer: Any) -> np.dtype:
    try:
        import onnx
    except Exception as exc:
        raise LowBitQuantizationUnavailableError(
            f"ONNX is unavailable: {type(exc).__name__}: {exc}"
        ) from exc

    mapping = {
        int(onnx.TensorProto.FLOAT): np.float32,
        int(onnx.TensorProto.FLOAT16): np.float16,
        int(onnx.TensorProto.BFLOAT16): np.float32,
    }
    return np.dtype(mapping.get(int(initializer.data_type), np.float32))


def _quantization_axis(candidate: _WeightCandidate, value: np.ndarray) -> int:
    axis = int(candidate.reduction_axis)
    if value.shape[axis] >= BLOCK_SIZE:
        return axis
    return int(np.argmax(value.shape))


def _quantize_int4_blocks(
    value: np.ndarray,
    axis: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, bool]:
    """Return int4 values, scales, zero points, and blocked granularity.

    Blocked tensors use asymmetric UINT4 values for accuracy. Small fallback
    tensors use signed symmetric INT4 because a scalar UINT4 zero point cannot
    be represented without an odd packed dimension.
    """

    value = np.asarray(value, dtype=np.float32)
    moved = np.moveaxis(value, axis, 0)
    reduction = int(moved.shape[0])
    block_count = max(1, int(np.ceil(reduction / BLOCK_SIZE)))
    if block_count <= 1:
        scale = np.array([max(float(np.max(np.abs(value))), 1.0e-8) / INT4_MAX], dtype=np.float32)
        quantized = np.clip(np.rint(value / scale[0]), -8, INT4_MAX).astype(np.int8)
        return quantized, scale, None, False

    padded_size = block_count * BLOCK_SIZE
    if padded_size > reduction:
        pad = [(0, 0)] * moved.ndim
        pad[0] = (0, padded_size - reduction)
        moved = np.pad(moved, pad, mode="constant")

    blocks = moved.reshape((block_count, BLOCK_SIZE, *moved.shape[1:]))
    low = np.minimum(np.min(blocks, axis=1), 0.0)
    high = np.maximum(np.max(blocks, axis=1), 0.0)
    scales = np.maximum((high - low) / 15.0, 1.0e-8)
    zero_points = np.clip(np.rint(-low / scales), 0, 15).astype(np.uint8)
    quantized = np.clip(
        np.rint(blocks / scales[:, None, ...] + zero_points[:, None, ...]),
        0,
        15,
    ).astype(np.uint8)
    if padded_size > reduction:
        quantized = quantized.reshape((padded_size, *moved.shape[1:]))[:reduction]
    quantized = np.moveaxis(quantized, 0, axis)
    scales = np.moveaxis(scales, 0, axis)
    zero_points = np.moveaxis(zero_points, 0, axis)
    return quantized, scales.astype(np.float32), zero_points, True


def _pack_int4_last_dim(quantized: np.ndarray) -> bytes:
    if quantized.shape[-1] % 2 != 0:
        raise LowBitQuantizationUnavailableError(
            "packed INT4 requires an even final weight dimension"
        )
    unsigned = (quantized.reshape(-1).astype(np.int16) & 0xF).astype(np.uint8)
    return (unsigned[0::2] | (unsigned[1::2] << 4)).tobytes()


def _replace_initializer(model: Any, old_name: str, new_initializers: list[Any]) -> None:
    model.graph.initializer.extend(new_initializers)
    uses = sum(
        1
        for node in model.graph.node
        for value in node.input
        if value == old_name
    )
    if uses == 0:
        for index in reversed(range(len(model.graph.initializer))):
            if model.graph.initializer[index].name == old_name:
                del model.graph.initializer[index]


def _append_value_info(model: Any, name: str, dtype: int, dims: list[int]) -> None:
    import onnx

    model.graph.value_info.append(
        onnx.helper.make_tensor_value_info(name, dtype, [int(dim) for dim in dims])
    )


def _insert_nodes_before(nodes: Any, target: Any, new_nodes: list[Any]) -> None:
    index = next(index for index, node in enumerate(nodes) if node is target)
    for offset, node in enumerate(new_nodes):
        nodes.insert(index + offset, node)


def _conv_weight_with_even_kernel(
    value: np.ndarray,
    node: Any,
) -> tuple[np.ndarray, list[int]]:
    dims = [int(dim) for dim in value.shape]
    if dims[-1] % 2 == 0:
        return value, dims
    auto_pad = ""
    dilation = [1, 1]
    for attribute in node.attribute:
        if attribute.name == "auto_pad":
            auto_pad = attribute.s.decode("utf-8", errors="replace")
        elif attribute.name == "dilations":
            values = [int(item) for item in attribute.ints]
            if len(values) == 2:
                dilation = values
    if auto_pad and auto_pad != "NOTSET":
        raise LowBitQuantizationUnavailableError(
            f"Conv {node.name or '<unnamed>'} uses auto_pad={auto_pad}; "
            "INT4 kernel-width padding is unsafe"
        )
    padded = np.pad(value, [(0, 0), (0, 0), (0, 0), (0, 1)], mode="constant")
    pads = [0, 0, 0, int(dilation[1])]
    for attribute in node.attribute:
        if attribute.name == "pads":
            existing = [int(item) for item in attribute.ints]
            if len(existing) == 4:
                pads = existing
                pads[3] += int(dilation[1])
            attribute.ints[:] = pads
            break
    else:
        import onnx

        node.attribute.append(onnx.helper.make_attribute("pads", pads))
    dims[-1] += 1
    return padded, dims


def _prepare_int4_model(model: Any) -> tuple[Any, dict[str, int]]:
    import onnx
    from onnx import numpy_helper

    all_candidates = _weight_candidates(model)
    candidates = _selected_weight_candidates(all_candidates)
    stats = {
        "candidates": len(all_candidates),
        "selected": len(candidates),
        "quantized_weights": 0,
        "skipped_weights": len(all_candidates) - len(candidates),
    }
    for candidate in candidates:
        weight = candidate.initializer
        value = numpy_helper.to_array(weight).astype(np.float32, copy=False)
        dims = [int(dim) for dim in value.shape]
        if candidate.kind == "conv":
            try:
                value, dims = _conv_weight_with_even_kernel(value, candidate.node)
            except LowBitQuantizationUnavailableError:
                stats["skipped_weights"] += 1
                continue
        elif dims[-1] % 2 != 0:
            stats["skipped_weights"] += 1
            continue

        axis = _quantization_axis(candidate, value)
        quantized, scales, zero_points, blocked = _quantize_int4_blocks(value, axis)
        if quantized.shape[-1] % 2 != 0:
            stats["skipped_weights"] += 1
            continue

        scale_dtype = _scale_dtype(weight)
        scales = scales.astype(scale_dtype, copy=False)
        quantized_type = onnx.TensorProto.UINT4 if blocked else onnx.TensorProto.INT4
        packed_name = _unique_name(model, f"{weight.name}__int4")
        scale_name = _unique_name(model, f"{weight.name}__int4_scale")
        zero_name = _unique_name(model, f"{weight.name}__int4_zero")
        dequant_name = _unique_name(model, f"{weight.name}__int4_dequant")
        packed_tensor = onnx.helper.make_tensor(
            name=packed_name,
            data_type=quantized_type,
            dims=dims,
            vals=_pack_int4_last_dim(quantized),
            raw=True,
        )
        scale_tensor = onnx.helper.make_tensor(
            name=scale_name,
            data_type=int(weight.data_type),
            dims=list(scales.shape),
            vals=scales.reshape(-1).tolist(),
        )
        new_initializers = [packed_tensor, scale_tensor]
        dequant_inputs = [packed_name, scale_name]
        if zero_points is not None:
            if zero_points.shape[-1] % 2 != 0:
                stats["skipped_weights"] += 1
                continue
            zero_tensor = onnx.helper.make_tensor(
                name=zero_name,
                data_type=onnx.TensorProto.UINT4,
                dims=list(zero_points.shape),
                vals=_pack_int4_last_dim(zero_points),
                raw=True,
            )
            new_initializers.append(zero_tensor)
            dequant_inputs.append(zero_name)
        attributes: dict[str, Any] = {}
        if blocked:
            attributes.update({"axis": axis, "block_size": BLOCK_SIZE})
        dequant_node = onnx.helper.make_node(
            "DequantizeLinear",
            inputs=dequant_inputs,
            outputs=[dequant_name],
            name=f"{weight.name}__int4_dequant_node",
            **attributes,
        )
        _insert_nodes_before(model.graph.node, candidate.node, [dequant_node])
        _append_value_info(model, dequant_name, int(weight.data_type), dims)
        candidate.node.input[candidate.input_index] = dequant_name
        _replace_initializer(model, weight.name, new_initializers)
        stats["quantized_weights"] += 1
    if stats["quantized_weights"] == 0:
        raise LowBitQuantizationUnavailableError(
            "INT4 found no eligible static MatMul, Gemm, or Conv weights"
        )
    return model, stats


def _prepare_mxfp4_model(model: Any) -> tuple[Any, dict[str, int]]:
    import onnx

    all_candidates = _weight_candidates(model)
    candidates = _selected_weight_candidates(all_candidates)
    stats = {
        "candidates": len(all_candidates),
        "selected": len(candidates),
        "quantized_weights": 0,
        "skipped_weights": len(all_candidates) - len(candidates),
    }
    for candidate in candidates:
        weight = candidate.initializer
        weight_shape = tuple(int(dim) for dim in weight.dims)
        if not weight_shape or max(weight_shape) <= BLOCK_SIZE:
            stats["skipped_weights"] += 1
            continue
        axis = _quantization_axis(candidate, np.empty(weight_shape, dtype=np.uint8))
        scale_name = _unique_name(model, f"{weight.name}__mxfp4_scale")
        packed_name = _unique_name(model, f"{weight.name}__mxfp4_qdq")
        dequant_name = _unique_name(model, f"{weight.name}__mxfp4_dequant")
        _insert_nodes_before(
            model.graph.node,
            candidate.node,
            [
                onnx.helper.make_node(
                    "DynamicScale",
                    inputs=[weight.name],
                    outputs=[scale_name],
                    name=f"{weight.name}__mxfp4_scale_node",
                    group_dim=axis,
                    group_size=BLOCK_SIZE,
                    output_dtype=int(onnx.TensorProto.FLOAT4E2M1),
                    scale_selection_method="floor",
                    zero_point_selection_method="None",
                ),
                onnx.helper.make_node(
                    "QuantizeLinear",
                    inputs=[weight.name, scale_name],
                    outputs=[packed_name],
                    name=f"{weight.name}__mxfp4_quant_node",
                    axis=axis,
                    block_size=BLOCK_SIZE,
                    output_dtype=int(onnx.TensorProto.FLOAT4E2M1),
                ),
                onnx.helper.make_node(
                    "DequantizeLinear",
                    inputs=[packed_name, scale_name],
                    outputs=[dequant_name],
                    name=f"{weight.name}__mxfp4_dequant_node",
                    axis=axis,
                    block_size=BLOCK_SIZE,
                ),
            ],
        )
        _append_value_info(model, dequant_name, int(weight.data_type), [int(dim) for dim in weight.dims])
        candidate.node.input[candidate.input_index] = dequant_name
        stats["quantized_weights"] += 1
    if stats["quantized_weights"] == 0:
        raise LowBitQuantizationUnavailableError(
            "MXFP4 found no eligible static MatMul, Gemm, or Conv weights"
        )
    return model, stats


def _save_model(model: Any, target: Path) -> None:
    import onnx

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp.onnx")
    temporary.unlink(missing_ok=True)
    onnx.save(model, str(temporary))
    temporary.replace(target)


def quantize_onnx_int4_for_migraphx(source_onnx: str | Path, output_onnx: str | Path) -> Path:
    """Create a MIGraphX-compatible weight-only INT4 Q/DQ graph."""

    source = Path(source_onnx)
    target = Path(output_onnx)
    if not source.is_file():
        raise FileNotFoundError(f"ONNX file not found: {source}")
    if target.is_file() and target.stat().st_mtime_ns >= source.stat().st_mtime_ns:
        return target
    import onnx

    model = onnx.load(str(source), load_external_data=False)
    model, _stats = _prepare_int4_model(model)
    for opset in model.opset_import:
        if opset.domain in {"", "ai.onnx"}:
            opset.version = max(int(opset.version), 22)
    _save_model(model, target)
    return target


def quantize_onnx_mxfp4_for_migraphx(source_onnx: str | Path, output_onnx: str | Path) -> Path:
    """Create an MXFP4 Q/DQ graph using MIGraphX's ONNX MX operators."""

    source = Path(source_onnx)
    target = Path(output_onnx)
    if not source.is_file():
        raise FileNotFoundError(f"ONNX file not found: {source}")
    if target.is_file() and target.stat().st_mtime_ns >= source.stat().st_mtime_ns:
        return target
    import onnx

    model = onnx.load(str(source), load_external_data=False)
    model, _stats = _prepare_mxfp4_model(model)
    for opset in model.opset_import:
        if opset.domain in {"", "ai.onnx"}:
            opset.version = max(int(opset.version), 24)
    _save_model(model, target)
    return target


def prepare_lowbit_onnx(
    precision: PrecisionMode,
    source_onnx: str | Path,
    output_onnx: str | Path,
) -> Path:
    if precision == "int4":
        return quantize_onnx_int4_for_migraphx(source_onnx, output_onnx)
    if precision == "mxfp4":
        return quantize_onnx_mxfp4_for_migraphx(source_onnx, output_onnx)
    raise LowBitQuantizationUnavailableError(
        f"{precision.upper()} is not a MIGraphX low-bit weight format"
    )


def _plain_matmul_model(path: Path) -> None:
    import onnx
    from onnx import TensorProto, helper

    rng = np.random.default_rng(19)
    weight = rng.normal(size=(64, 96)).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["input", "weight"], ["output"])],
        "plain_matmul_probe",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 64])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [2, 96])],
        [helper.make_tensor("weight", TensorProto.FLOAT, [64, 96], weight.reshape(-1).tolist())],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 22)], ir_version=10)
    onnx.save(model, str(path))


def _run_migraphx_graph(
    path: Path,
    input_value: np.ndarray,
    *,
    output_shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    import migraphx as mx

    program = mx.parse_onnx(str(path))
    program.compile(mx.get_target("gpu"))
    parameters = program.get_parameter_shapes()
    input_names = [name for name in parameters if "#output_" not in name]
    if len(input_names) != 1:
        raise RuntimeError(f"probe expected one model input, found {input_names}")
    result = program.run({input_names[0]: mx.argument(input_value)})
    return np.asarray(result, dtype=np.float32).reshape(output_shape or input_value.shape)


def _mxfp4_direct_model(path: Path) -> None:
    import onnx
    from onnx import TensorProto, helper

    nodes = [
        helper.make_node(
            "DynamicScale",
            ["input"],
            ["scale"],
            group_dim=0,
            group_size=BLOCK_SIZE,
            output_dtype=int(TensorProto.FLOAT4E2M1),
            scale_selection_method="floor",
            zero_point_selection_method="None",
        ),
        helper.make_node(
            "QuantizeLinear",
            ["input", "scale"],
            ["quantized"],
            axis=0,
            block_size=BLOCK_SIZE,
            output_dtype=int(TensorProto.FLOAT4E2M1),
        ),
        helper.make_node(
            "DequantizeLinear",
            ["quantized", "scale"],
            ["output"],
            axis=0,
            block_size=BLOCK_SIZE,
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "mxfp4_direct_probe",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [64, 64])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [64, 64])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 24)], ir_version=10)
    onnx.save(model, str(path))


def _probe_mxfp4_direct() -> tuple[bool, str]:
    try:
        with tempfile.TemporaryDirectory(prefix="d2s-migraphx-mxfp4-direct-probe-") as directory:
            path = Path(directory) / "mxfp4_direct.onnx"
            _mxfp4_direct_model(path)
            input_value = np.random.default_rng(23).normal(size=(64, 64)).astype(np.float32)
            output = _run_migraphx_graph(path, input_value)
            if not np.isfinite(output).all():
                return False, "MIGraphX MXFP4 direct probe produced NaN or Inf"
            max_diff = float(np.max(np.abs(output - input_value)))
            if max_diff <= PROBE_MINQUANT_DIFF:
                return False, (
                    "MIGraphX MXFP4 direct probe was numerically identical to its input; "
                    "the GPU target lowered quantization as an identity operation"
                )
            return True, (
                "MIGraphX MXFP4 weight-only quantization is active "
                f"(direct probe max delta {max_diff:.6g})."
            )
    except Exception as exc:  # noqa: BLE001 - availability probe must fail closed
        return False, f"MIGraphX MXFP4 direct probe failed: {type(exc).__name__}: {exc}"


@cache
def _probe_result(precision: LowBitPrecision) -> tuple[bool, str]:
    direct_reason: str | None = None
    if precision == "mxfp4":
        direct_available, direct_reason = _probe_mxfp4_direct()
        if not direct_available:
            return direct_available, direct_reason

    try:
        with tempfile.TemporaryDirectory(prefix=f"d2s-migraphx-{precision}-probe-") as directory:
            root = Path(directory)
            plain = root / "plain.onnx"
            quantized = root / f"{precision}.onnx"
            _plain_matmul_model(plain)
            prepare_lowbit_onnx(precision, plain, quantized)
            input_value = np.random.default_rng(23).normal(size=(2, 64)).astype(np.float32)
            reference = _run_migraphx_graph(plain, input_value, output_shape=(2, 96))
            candidate = _run_migraphx_graph(quantized, input_value, output_shape=(2, 96))
            if candidate.shape != reference.shape:
                return False, (
                    f"MIGraphX {precision.upper()} probe changed output shape "
                    f"{candidate.shape} != {reference.shape}"
                )
            if not np.isfinite(candidate).all():
                return False, f"MIGraphX {precision.upper()} probe produced NaN or Inf"
            zero_count = int(np.count_nonzero(candidate == 0))
            if zero_count:
                return False, f"MIGraphX {precision.upper()} probe produced {zero_count} zero values"
            max_diff = float(np.max(np.abs(candidate - reference)))
            if max_diff <= PROBE_MINQUANT_DIFF:
                return False, (
                    f"MIGraphX {precision.upper()} weight-constant probe was numerically identical "
                    "to FP32; the GPU target optimized away weight quantization"
                )
            return True, direct_reason or (
                f"MIGraphX {precision.upper()} weight-only quantization is active "
                f"(probe max delta {max_diff:.6g})."
            )
    except Exception as exc:  # noqa: BLE001 - availability probe must fail closed
        return False, f"MIGraphX {precision.upper()} probe failed: {type(exc).__name__}: {exc}"


def quantization_available(precision: PrecisionMode) -> tuple[bool, str]:
    if precision not in LOWBIT_PRECISIONS:
        return False, f"{precision.upper()} is not a MIGraphX low-bit weight format."
    return _probe_result(precision)


def clear_probe_cache() -> None:
    """Clear cached hardware probes for tests and runtime device changes."""

    _probe_result.cache_clear()


__all__ = [
    "BLOCK_SIZE",
    "LowBitPrecision",
    "LowBitQuantizationUnavailableError",
    "clear_probe_cache",
    "prepare_lowbit_onnx",
    "quantization_available",
    "quantize_onnx_int4_for_migraphx",
    "quantize_onnx_mxfp4_for_migraphx",
]
