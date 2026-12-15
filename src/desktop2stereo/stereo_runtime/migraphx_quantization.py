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
from typing import Any

import numpy as np
import torch

from stereo_runtime.progress import activity_progress

QUANTIZABLE_CONV_OPS = ("Conv",)


class QuantizationUnavailableError(RuntimeError):
    """Raised when the optional offline quantizer cannot process a graph."""


_PROTOBUF_EXTERNAL_DATA_THRESHOLD = 1_800_000_000


def _model_uses_external_data(model: Any) -> bool:
    try:
        import onnx
    except Exception as exc:
        raise QuantizationUnavailableError(f"onnx is unavailable: {type(exc).__name__}: {exc}") from exc

    external = int(onnx.TensorProto.EXTERNAL)
    return any(
        int(initializer.data_location) == external
        or any(str(item.key) == "location" and bool(item.value) for item in initializer.external_data)
        for initializer in model.graph.initializer
    )


def onnx_source_uses_external_data(path: str | Path) -> bool:
    """Return whether a model needs ONNX external-data storage."""

    try:
        import onnx
    except Exception as exc:
        raise QuantizationUnavailableError(f"onnx is unavailable: {type(exc).__name__}: {exc}") from exc

    source = Path(path)
    model = onnx.load(str(source), load_external_data=False)
    return _model_uses_external_data(model) or source.stat().st_size >= _PROTOBUF_EXTERNAL_DATA_THRESHOLD


def remove_onnx_with_external_data(path: str | Path) -> None:
    """Remove a generated ONNX model and the single sidecar used by D2S.

    Windows can keep a parser handle open briefly after TensorRT has consumed
    the graph. Cleanup is best-effort and must never invalidate a completed
    engine build.
    """

    target = Path(path)
    for candidate in (target, target.with_name(target.name + ".data")):
        try:
            candidate.unlink(missing_ok=True)
        except PermissionError:
            continue


def save_onnx_model(model: Any, target: str | Path) -> None:
    """Save an ONNX model inline or with external data when needed."""

    import onnx

    output = Path(target)
    output.parent.mkdir(parents=True, exist_ok=True)
    external_data = (
        sum(len(initializer.raw_data) for initializer in model.graph.initializer)
        >= _PROTOBUF_EXTERNAL_DATA_THRESHOLD
    )
    remove_onnx_with_external_data(output)
    if external_data:
        onnx.save_model(
            model,
            str(output),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=output.name + ".data",
            size_threshold=0,
        )
    else:
        onnx.save(model, str(output))


_FP16_QUANTIZED_OP_BLOCK_LIST = [
    "QLinearConv",
    "QLinearMatMul",
    "QLinearAdd",
    "QLinearMul",
    "QLinearAveragePool",
    "QLinearGlobalAveragePool",
    "QLinearLeakyRelu",
    "QLinearSigmoid",
    "QuantizeLinear",
    "DequantizeLinear",
    "DynamicQuantizeLinear",
    "MatMulInteger",
    "ConvInteger",
    "DynamicScale",
    "GatherBlockQuantized",
    "MatMulNBits",
    # MIGraphX parses Resize scales/sizes as FP32 metadata even when the data
    # path is FP16. Keep the operator boundary typed correctly; its output is
    # cast back by the surrounding lowered graph.
    "Resize",
]


def _repair_quantized_boundary_types(model: Any) -> int:
    """Keep QuantizeLinear input and scale types aligned after FP16 lowering.

    ORT's converter can make an upstream tensor FP16 while leaving the
    QuantizeLinear scale FP32. ONNX Runtime accepts the mismatch in some paths,
    but MIGraphX correctly rejects it, and changing QLinearConv scales to FP16
    is not supported either. Insert a tiny cast at the quantization boundary so
    the surrounding graph can remain FP16 without changing quantized kernels.
    """

    import onnx
    from onnx import helper

    initializers = {initializer.name: initializer for initializer in model.graph.initializer}
    producers = {output: node for node in model.graph.node for output in node.output if output}
    value_types = {
        value.name: int(value.type.tensor_type.elem_type)
        for value in (*model.graph.input, *model.graph.output, *model.graph.value_info)
        if value.name and int(value.type.tensor_type.elem_type)
    }
    value_types.update(
        {name: int(initializer.data_type) for name, initializer in initializers.items()}
    )
    names = set(value_types).union(producers)

    def unique(base: str) -> str:
        candidate = base
        index = 1
        while candidate in names:
            candidate = f"{base}_{index}"
            index += 1
        names.add(candidate)
        return candidate

    def source_type(name: str) -> int | None:
        # Shape value_info can be stale after the ORT rewrite. A previous Cast
        # is the authoritative producer type at this stage.
        producer = producers.get(name)
        if producer is not None and producer.op_type == "Cast":
            return next(
                (int(attribute.i) for attribute in producer.attribute if attribute.name == "to"),
                None,
            )
        return value_types.get(name)

    consumers: dict[str, list[Any]] = {}
    for consumer in model.graph.node:
        for input_name in consumer.input:
            if input_name:
                consumers.setdefault(input_name, []).append(consumer)

    repaired = 0
    nodes = []
    for node in model.graph.node:
        target_type = None
        boundary_name = None
        if node.op_type == "Resize" and node.input and node.input[0]:
            # MIGraphX parses Resize data in FP32 and lowers it later. If the
            # converter left a single-consumer FP16 Cast here, retarget that
            # Cast instead of creating a nested FP32 Cast that MIGraphX cannot
            # disambiguate.
            producer = producers.get(node.input[0])
            if (
                producer is not None
                and producer.op_type == "Cast"
                and consumers.get(producer.output[0]) == [node]
            ):
                for attribute in producer.attribute:
                    if attribute.name == "to":
                        attribute.i = int(onnx.TensorProto.FLOAT)
            else:
                target_type = int(onnx.TensorProto.FLOAT)
                boundary_name = "resize"
        elif node.op_type == "QuantizeLinear" and len(node.input) >= 2:
            scale = initializers.get(node.input[1])
            target_type = int(scale.data_type) if scale is not None else value_types.get(node.input[1])
            boundary_name = "quant"
        if (
            target_type in {
                int(onnx.TensorProto.FLOAT),
                int(onnx.TensorProto.FLOAT16),
                int(onnx.TensorProto.BFLOAT16),
            }
            and source_type(node.input[0]) != target_type
        ):
            cast_output = unique(f"{node.input[0]}__d2s_{boundary_name}_boundary")
            nodes.append(
                helper.make_node(
                    "Cast",
                    [node.input[0]],
                    [cast_output],
                    name=f"{node.name or node.output[0]}__d2s_{boundary_name}_boundary_cast",
                    to=target_type,
                )
            )
            node.input[0] = cast_output
            repaired += 1
        nodes.append(node)
    if repaired:
        del model.graph.node[:]
        model.graph.node.extend(nodes)
    return repaired


def _deduplicate_onnx_producers(model: Any) -> int:
    """Remove duplicate Cast producers emitted by ORT's FP16 rewrite.

    ORT can append a type-repair Cast without renaming its output, leaving two
    nodes that produce the same tensor. The repair Cast can even consume its
    own output, creating a self-cycle. Remove self-referential duplicates and
    retain the last valid producer before adding our uniquely named boundary
    Cast.
    """

    nodes = list(model.graph.node)
    producers: dict[str, list[int]] = {}
    for index, node in enumerate(nodes):
        for output in node.output:
            if output:
                producers.setdefault(output, []).append(index)

    duplicate_outputs = {name for name, indices in producers.items() if len(indices) > 1}
    if not duplicate_outputs:
        return 0

    preferred_producer = {}
    for name in duplicate_outputs:
        candidates = producers[name]
        preferred_producer[name] = next(
            (index for index in reversed(candidates) if name not in nodes[index].input),
            candidates[-1],
        )

    remove: set[int] = set()
    for name in duplicate_outputs:
        for index in producers[name]:
            if index == preferred_producer[name]:
                continue
            node = nodes[index]
            outputs = [output for output in node.output if output]
            if outputs and all(
                output in preferred_producer and preferred_producer[output] != index
                for output in outputs
            ):
                remove.add(index)
    if not remove:
        return 0

    kept_nodes = [node for index, node in enumerate(nodes) if index not in remove]
    del model.graph.node[:]
    model.graph.node.extend(kept_nodes)

    seen_value_info = set()
    kept_value_info = []
    for value_info in model.graph.value_info:
        if value_info.name in duplicate_outputs or value_info.name in seen_value_info:
            continue
        seen_value_info.add(value_info.name)
        kept_value_info.append(value_info)
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_value_info)
    return len(remove)


def _normalize_cast_value_info(model: Any) -> int:
    """Make Cast output element types explicit for MIGraphX shape inference."""

    from onnx import helper

    existing = {value.name: value for value in model.graph.value_info if value.name}
    changed = 0
    for node in model.graph.node:
        if node.op_type != "Cast" or not node.output:
            continue
        target_type = next(
            (int(attribute.i) for attribute in node.attribute if attribute.name == "to"),
            None,
        )
        if target_type is None:
            continue
        output = node.output[0]
        value_info = existing.get(output)
        if value_info is not None:
            if int(value_info.type.tensor_type.elem_type) != target_type:
                value_info.type.tensor_type.elem_type = target_type
                changed += 1
            continue
        shape = None
        source_info = existing.get(node.input[0])
        if source_info is not None and source_info.type.tensor_type.HasField("shape"):
            shape = [
                int(dim.dim_value) if dim.HasField("dim_value") else dim.dim_param
                for dim in source_info.type.tensor_type.shape.dim
            ]
        value_info = helper.make_tensor_value_info(output, target_type, shape)
        model.graph.value_info.append(value_info)
        existing[output] = value_info
        changed += 1

    seen = set()
    deduplicated = []
    for value_info in model.graph.value_info:
        if value_info.name in seen:
            continue
        seen.add(value_info.name)
        deduplicated.append(value_info)
    if len(deduplicated) != len(model.graph.value_info):
        del model.graph.value_info[:]
        model.graph.value_info.extend(deduplicated)
        changed += 1
    return changed


def _topologically_sort_graph(graph: Any) -> int:
    """Sort ONNX nodes after precision rewriting.

    ONNX Runtime's FP16 converter can append casts and leave consumers before
    their producers. ONNX permits the unsorted data structure, but MIGraphX's
    parser rejects it even after its internal sort attempt.
    """

    remaining = list(graph.node)
    available = {
        value.name
        for value in (*graph.input, *graph.initializer)
        if value.name
    }
    ordered = []
    while remaining:
        pending = []
        progressed = False
        for node in remaining:
            if all(not name or name in available for name in node.input):
                ordered.append(node)
                available.update(name for name in node.output if name)
                progressed = True
            else:
                pending.append(node)
        if not progressed:
            unresolved = [node.name or node.op_type for node in pending[:8]]
            raise QuantizationUnavailableError(
                "Unable to topologically sort the FP16 ONNX graph; "
                f"unresolved nodes: {unresolved}"
            )
        remaining = pending
    changed = any(before is not after for before, after in zip(graph.node, ordered))
    if changed:
        del graph.node[:]
        graph.node.extend(ordered)
    return int(changed)


def lower_onnx_float_ops_to_fp16(
    source_onnx: str | Path,
    output_onnx: str | Path,
) -> Path:
    """Lower non-quantized float compute to FP16.

    Quantized operators and their scale/zero-point inputs keep their original
    types. The public I/O boundary also stays unchanged so the provider can
    continue accepting the same GPU tensor layout. Unsupported operators fall
    back to FP16 instead of silently remaining in FP32.
    """

    import onnx
    from onnxruntime.transformers import float16

    source = Path(source_onnx)
    target = Path(output_onnx)
    model = onnx.load(str(source))
    block_list = set(float16.DEFAULT_OP_BLOCK_LIST).union(_FP16_QUANTIZED_OP_BLOCK_LIST)
    node_block_list = [
        node.name
        for node in model.graph.node
        if node.name and node.op_type in block_list
    ]
    converted = float16.convert_float_to_float16(
        model,
        keep_io_types=True,
        disable_shape_infer=False,
        op_block_list=sorted(block_list),
        node_block_list=node_block_list,
    )
    _deduplicate_onnx_producers(converted)
    _repair_quantized_boundary_types(converted)
    _deduplicate_onnx_producers(converted)
    _normalize_cast_value_info(converted)
    _topologically_sort_graph(converted.graph)
    save_onnx_model(converted, target)
    return target


def _onnx_constant_tensor_map(model: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return initializer and Constant-node tensors keyed by output name."""

    import numpy as np
    from onnx import numpy_helper

    initializers = {item.name: item for item in model.graph.initializer}
    constants: dict[str, Any] = {}
    for node in model.graph.node:
        if node.op_type != "Constant" or not node.output:
            continue
        attribute = next((item for item in node.attribute if item.name == "value"), None)
        if attribute is not None and attribute.t is not None:
            constants[node.output[0]] = attribute.t
            continue
        for item in node.attribute:
            if item.name == "value_float":
                constants[node.output[0]] = numpy_helper.from_array(
                    np.asarray([item.f], dtype=np.float32)
                )
                break
            if item.name == "value_floats":
                constants[node.output[0]] = numpy_helper.from_array(
                    np.asarray(list(item.floats), dtype=np.float32)
                )
                break
            if item.name == "value_int":
                constants[node.output[0]] = numpy_helper.from_array(
                    np.asarray([item.i], dtype=np.int64)
                )
                break
            if item.name == "value_ints":
                constants[node.output[0]] = numpy_helper.from_array(
                    np.asarray(list(item.ints), dtype=np.int64)
                )
                break
    return initializers, constants


def validate_prequantized_qdq_onnx(path: str | Path) -> dict[str, Any]:
    """Validate an offline-produced standard INT8 Q/DQ ONNX graph.

    The Quark experiment compiles pre-quantized graphs directly rather than
    re-running ORT/ModelOpt quantization inside TensorRT or MIGraphX.  This
    validator fails closed when custom domains, non-standard quantization
    operators, non-constant scales, or missing Q/DQ pairs are encountered.
    All Q/DQ scale tensors must be finite and strictly positive.
    """

    import numpy as np
    import onnx

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"ONNX file not found: {source}")
    try:
        model = onnx.load(str(source), load_external_data=False)
    except Exception as exc:
        raise QuantizationUnavailableError(
            f"failed to load prequantized QDQ ONNX {source.name}: {exc}"
        ) from exc

    allowed_domains = {"", "ai.onnx"}
    unsupported_domains = sorted(
        {
            str(node.domain or "")
            for node in model.graph.node
            if str(node.domain or "") not in allowed_domains
        }
    )
    if unsupported_domains:
        raise QuantizationUnavailableError(
            "pre-quantized INT8 graph contains unsupported operator domains: "
            f"{unsupported_domains}"
        )

    forbidden_quant_ops = {
        "ExtendedQuantizeLinear",
        "ExtendedDequantizeLinear",
        "BFPQuantizeDequantize",
        "MXQuantizeDequantize",
    }
    forbidden = sorted(
        {
            node.op_type
            for node in model.graph.node
            if node.op_type in forbidden_quant_ops
            or "bfp" in node.op_type.casefold()
            or "mxquant" in node.op_type.casefold()
        }
    )
    if forbidden:
        raise QuantizationUnavailableError(
            "pre-quantized INT8 graph contains custom/block or MX quantized operators: "
            f"{forbidden}"
        )

    forbidden_tensor_types = {
        value
        for name in ("FLOAT8E4M3FN", "FLOAT8E5M2", "FLOAT4E2M1")
        if (value := getattr(onnx.TensorProto, name, None)) is not None
    }
    if any(int(item.data_type) in forbidden_tensor_types for item in model.graph.initializer):
        raise QuantizationUnavailableError(
            "pre-quantized INT8 graph contains FP8/FP4 initializers; standard INT8 QDQ was required"
        )

    initializers, constants = _onnx_constant_tensor_map(model)
    quantize_count = 0
    dequantize_count = 0
    scale_count = 0
    zero_point_count = 0
    dequantized_outputs: set[str] = set()

    for node in model.graph.node:
        if node.op_type not in {"QuantizeLinear", "DequantizeLinear"}:
            continue
        if node.op_type == "QuantizeLinear":
            quantize_count += 1
        else:
            dequantize_count += 1
        if len(node.input) < 2 or not node.input[1]:
            raise QuantizationUnavailableError(
                f"{node.op_type} node {node.name!r} is missing its required scale input"
            )
        scale_name = node.input[1]
        scale_tensor = initializers.get(scale_name) or constants.get(scale_name)
        if scale_tensor is None:
            raise QuantizationUnavailableError(
                f"{node.op_type} node {node.name!r} has non-constant scale {scale_name!r}"
            )
        scale = _initializer_array(scale_tensor, source.parent)
        if (
            scale.size == 0
            or scale.ndim > 1
            or not np.issubdtype(scale.dtype, np.floating)
            or not bool(np.isfinite(scale).all())
            or bool(np.any(scale <= 0.0))
        ):
            raise QuantizationUnavailableError(
                f"{node.op_type} node {node.name!r} has an invalid scale tensor "
                f"(shape={tuple(scale.shape)}, dtype={scale.dtype})"
            )
        scale_count += 1

        if len(node.input) >= 3 and node.input[2]:
            zero_name = node.input[2]
            zero_tensor = initializers.get(zero_name) or constants.get(zero_name)
            if zero_tensor is None:
                raise QuantizationUnavailableError(
                    f"{node.op_type} node {node.name!r} has non-constant zero_point {zero_name!r}"
                )
            zero_point = _initializer_array(zero_tensor, source.parent)
            if zero_point.dtype not in (np.dtype(np.int8), np.dtype(np.uint8)):
                raise QuantizationUnavailableError(
                    f"{node.op_type} node {node.name!r} has unsupported zero_point dtype "
                    f"{zero_point.dtype}"
                )
            zero_point_count += 1

        if node.op_type == "DequantizeLinear":
            dequantized_outputs.update(name for name in node.output if name)

    if quantize_count == 0 or dequantize_count == 0:
        raise QuantizationUnavailableError(
            "pre-quantized INT8 graph must contain both QuantizeLinear and DequantizeLinear nodes"
        )

    quantized_compute_ops: dict[str, int] = {}
    dequantized_values = set(dequantized_outputs)
    counted_indices: set[int] = set()
    passthrough_ops = {
        "Reshape",
        "Transpose",
        "Squeeze",
        "Unsqueeze",
        "Identity",
        "Cast",
        "Pad",
        "Slice",
    }
    # Hold one wrapper per node for the full reachability loop. Protobuf
    # repeated-container access can recreate wrapper objects whose Python
    # ``id()`` values are reused, which would make identity-based deduplication
    # undercount quantized operators on large graphs.
    node_entries = list(enumerate(model.graph.node))
    changed = True
    while changed:
        changed = False
        for index, node in node_entries:
            if node.op_type in {"QuantizeLinear", "DequantizeLinear", "Constant"}:
                continue
            if not any(name in dequantized_values for name in node.input):
                continue
            if (
                node.op_type in {"Conv", "ConvTranspose", "MatMul", "Gemm"}
                and index not in counted_indices
            ):
                counted_indices.add(index)
                quantized_compute_ops[node.op_type] = quantized_compute_ops.get(node.op_type, 0) + 1
            if node.op_type in passthrough_ops:
                for name in node.output:
                    if name and name not in dequantized_values:
                        dequantized_values.add(name)
                        changed = True

    total_quantized_compute_ops = sum(quantized_compute_ops.values())
    if total_quantized_compute_ops == 0:
        raise QuantizationUnavailableError(
            "pre-quantized INT8 graph has no quantized Conv/MatMul/Gemm consumers"
        )

    return {
        "path": str(source),
        "quantize_nodes": quantize_count,
        "dequantize_nodes": dequantize_count,
        "scale_count": scale_count,
        "zero_point_count": zero_point_count,
        "quantized_compute_ops": quantized_compute_ops,
        "total_quantized_compute_ops": total_quantized_compute_ops,
        "domains": sorted(allowed_domains),
    }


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
    float_type = int(onnx.TensorProto.FLOAT)
    for value_info in (*model.graph.input, *model.graph.output):
        elem_type = int(value_info.type.tensor_type.elem_type)
        if elem_type and elem_type != float_type:
            return False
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

    return _quantize_onnx_int8(
        source_onnx,
        output_onnx,
        calibration_data=calibration_data,
        qdq=False,
        require_float32=True,
    )


def quantize_onnx_int8_qdq(
    source_onnx: str | Path,
    output_onnx: str | Path,
    *,
    calibration_data: Sequence[torch.Tensor],
) -> Path:
    """Create a TensorRT-compatible INT8 Q/DQ graph with conservative scope.

    TensorRT's builder calibrated every eligible transformer layer in the INT8
    experiment, which degraded depth ranking even when the tensors remained
    finite. This path uses the same conservative convolution-only selection as
    the validated AMD path, but emits Q/DQ operators that TensorRT can fuse.
    """

    return _quantize_onnx_int8(
        source_onnx,
        output_onnx,
        calibration_data=calibration_data,
        qdq=True,
        require_float32=False,
    )


def _tensorrt_int8_nodes(model: Any) -> list[str] | None:
    """Select only convolution blocks that tolerate TensorRT INT8.

    Transformer backbones can quantize their patch embedding without changing
    the final depth topology materially. The DPT depth heads used by FlashDepth
    are much more sensitive: quantizing the projection, resize, refinenet, and
    output convolutions compounds activation error into structured block noise.
    Keep the complete FlashDepth depth head in floating point and limit INT8 to
    the backbone patch embedding. DA3 keeps its existing refiner/output
    exclusions.
    """

    convs = [node for node in model.graph.node if node.op_type == "Conv"]
    names = [node.name for node in convs]
    is_flashdepth = any("/depth_head/" in name for name in names) and any(
        "/patch_embed/" in name and "/backbone/patch_embed/" not in name for name in names
    )
    if is_flashdepth:
        selected = [name for name in names if "/patch_embed/" in name]
        return selected or None

    is_da3 = any("/backbone/patch_embed/proj/Conv" in name for name in names)
    if not is_da3:
        return None
    selected = [
        name
        for name in names
        if "refinenet" not in name.casefold()
        and "output_conv" not in name.casefold()
    ]
    return selected or None


def _migraphx_int8_nodes(model: Any) -> list[str] | None:
    """Keep sensitive InfiniDepth conv encoders in floating point.

    MIGraphX's QLinear path applies to every selected Conv. InfiniDepth's
    residual basic encoder is sensitive to per-tensor input quantization, so
    keep that encoder floating and quantize only the patch embedding.
    """

    conv_names = [node.name for node in model.graph.node if node.op_type == "Conv"]
    is_infinidepth = any("/basic_encoder/" in name.casefold() for name in conv_names)
    if not is_infinidepth:
        return None
    selected = [name for name in conv_names if "/patch_embed/" in name.casefold()]
    return selected or None


def _initializer_array(initializer: Any, external_data_dir: Path | None) -> np.ndarray:
    import onnx
    from onnx import external_data_helper, numpy_helper

    if int(initializer.data_location) == int(onnx.TensorProto.EXTERNAL) and not initializer.raw_data:
        if external_data_dir is None:
            raise QuantizationUnavailableError(
                "External ONNX initializer requires a sidecar directory"
            )
        external_data_helper.load_external_data_for_tensor(
            initializer,
            str(external_data_dir),
        )
    return numpy_helper.to_array(initializer)


def _restore_qdq_conv_biases(model: Any, *, external_data_dir: Path | None = None) -> None:
    """Restore Conv biases to float initializers after ORT Q/DQ quantization.

    ONNX Runtime emits an INT32 DequantizeLinear pair for Conv bias tensors in
    QDQ mode. TensorRT's ONNX parser expects Conv bias inputs to be floating
    point and rejects the INT32 dequantize node. Reconstructing the tiny bias
    tensor as float is exact for inference and keeps the rest of the Q/DQ graph
    intact.
    """

    from onnx import numpy_helper

    initializers = {item.name: item for item in model.graph.initializer}
    producers = {
        output: node
        for node in model.graph.node
        for output in node.output
    }
    consumed: dict[str, int] = {}
    for consumer in model.graph.node:
        for input_name in consumer.input:
            consumed[input_name] = consumed.get(input_name, 0) + 1
    float_bias_cache: dict[str, str] = {}
    removed_nodes: set[int] = set()
    new_initializers = []

    for node in model.graph.node:
        if node.op_type != "Conv" or len(node.input) < 3:
            continue
        dequant = producers.get(node.input[2])
        if dequant is None or dequant.op_type != "DequantizeLinear" or not dequant.input:
            continue
        quantized_name = dequant.input[0]
        scale_name = dequant.input[1] if len(dequant.input) > 1 else ""
        zero_name = dequant.input[2] if len(dequant.input) > 2 else ""
        if quantized_name not in initializers or scale_name not in initializers:
            continue

        cached_name = float_bias_cache.get(quantized_name)
        if cached_name is None:
            quantized = _initializer_array(initializers[quantized_name], external_data_dir)
            scale = _initializer_array(initializers[scale_name], external_data_dir)
            zero_point = (
                _initializer_array(initializers[zero_name], external_data_dir)
                if zero_name in initializers
                else 0
            )
            restored = ((quantized.astype(np.float64) - zero_point) * scale).astype(
                np.float32,
                copy=False,
            )
            cached_name = _unique_tensor_name(model, f"{node.input[2]}__float_bias")
            float_bias_cache[quantized_name] = cached_name
            new_initializers.append(numpy_helper.from_array(restored, name=cached_name))
        node.input[2] = cached_name
        if consumed.get(dequant.output[0], 0) == 1:
            removed_nodes.add(id(dequant))

    if new_initializers:
        model.graph.initializer.extend(new_initializers)
    if removed_nodes:
        for index in reversed(range(len(model.graph.node))):
            if id(model.graph.node[index]) in removed_nodes:
                del model.graph.node[index]


def _unique_tensor_name(model: Any, base: str) -> str:
    names = {
        item.name
        for item in (*model.graph.initializer, *model.graph.input, *model.graph.output)
    }
    names.update(output for node in model.graph.node for output in node.output)
    if base not in names:
        return base
    index = 1
    while f"{base}_{index}" in names:
        index += 1
    return f"{base}_{index}"


def _quantize_onnx_int8(
    source_onnx: str | Path,
    output_onnx: str | Path,
    *,
    calibration_data: Sequence[torch.Tensor],
    qdq: bool,
    require_float32: bool,
) -> Path:
    if not calibration_data:
        raise ValueError("INT8 quantization requires calibration data")

    source = Path(source_onnx)
    target = Path(output_onnx)
    if not source.is_file():
        raise FileNotFoundError(f"ONNX file not found: {source}")
    if require_float32 and not onnx_source_is_float32(source):
        raise QuantizationUnavailableError(
            f"INT8 source is not a genuinely float32 ONNX graph: {source}"
        )

    import onnx

    metadata_model = onnx.load(str(source), load_external_data=False)
    external_data = onnx_source_uses_external_data(source)
    selected_ops = [
        op_type
        for op_type in QUANTIZABLE_CONV_OPS
        if any(node.op_type == op_type for node in metadata_model.graph.node)
    ]
    if not selected_ops:
        raise QuantizationUnavailableError(
            "INT8 quantization requires at least one Conv node"
        )

    input_name = _single_onnx_input_name(metadata_model)
    reader = _TensorCalibrationReader(input_name, calibration_data)
    CalibrationMethod, QuantFormat, QuantType, quantize_static = _import_quantizer()

    target.parent.mkdir(parents=True, exist_ok=True)
    prepared_source = source.with_name(source.name + f".quant_source_{target.stem}.onnx")
    remove_onnx_with_external_data(prepared_source)
    remove_onnx_with_external_data(target)

    format_name = "Q/DQ" if qdq else "QLinear"
    nodes_to_quantize = (
        _tensorrt_int8_nodes(metadata_model)
        if qdq
        else _migraphx_int8_nodes(metadata_model)
    )
    extra_options = {"MinimumRealRange": 1.0e-5}
    if qdq:
        # TensorRT's Q/DQ importer requires symmetric activations and weights.
        extra_options.update(
            {
                "ActivationSymmetric": True,
                "WeightSymmetric": True,
                "CalibTensorRangeSymmetric": True,
            }
        )

    try:
        # ONNX Runtime must receive a stable file path for external-data
        # models. Passing a ModelProto makes its quantizer copy tensors into a
        # temporary directory, then leave the generated graph pointing at a
        # deleted ORT temp file. Keep the prepared metadata in the source
        # directory so existing relative external-data references remain valid.
        # ONNX 1.22 emits IR v13 metadata by default, while some ONNX Runtime
        # quantization calibrators accept only IR v10-v11. These exports use
        # no newer graph features, so lowering the wrapper metadata is safe.
        metadata_model.ir_version = min(int(metadata_model.ir_version), 10)
        onnx.save(metadata_model, str(prepared_source))

        with activity_progress(f"Quantizing INT8 {format_name} graph: {target.name}"):
            quantize_static(
                str(prepared_source),
                str(target),
                reader,
                quant_format=QuantFormat.QDQ if qdq else QuantFormat.QOperator,
                per_channel=False,
                activation_type=QuantType.QInt8,
                weight_type=QuantType.QInt8,
                calibrate_method=CalibrationMethod.MinMax,
                op_types_to_quantize=selected_ops,
                nodes_to_quantize=nodes_to_quantize,
                use_external_data_format=external_data,
                # Keep very small activation ranges representable on the depth
                # head's near-zero response instead of collapsing them to zero.
                extra_options=extra_options,
            )
        if qdq:
            quantized_model = onnx.load(str(target), load_external_data=False)
            _restore_qdq_conv_biases(
                quantized_model,
                external_data_dir=target.parent,
            )
            onnx.save(quantized_model, str(target))
        else:
            # MIGraphX's program-wide quantize_fp16 pass can rewrite QLinear
            # operators into a constant half graph. Lower only the non-integer
            # ONNX nodes so the calibrated INT8 kernels stay intact.
            lower_onnx_float_ops_to_fp16(target, target)
        return target
    except Exception:
        remove_onnx_with_external_data(target)
        raise
    finally:
        remove_onnx_with_external_data(prepared_source)
