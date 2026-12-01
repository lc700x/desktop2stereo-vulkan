from __future__ import annotations

import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def _onnx_working_directory(onnx_path: Path) -> Iterator[None]:
    """Resolve relative external-data locations against the ONNX artifact."""
    previous = Path.cwd()
    try:
        os.chdir(onnx_path.parent)
        yield
    finally:
        os.chdir(previous)


def _atomic_save_onnx(model, onnx_path: Path) -> None:
    import onnx

    temporary_path = onnx_path.with_name(f".{onnx_path.name}.{os.getpid()}.tmp")
    try:
        onnx.save(model, str(temporary_path))
        os.replace(temporary_path, onnx_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def normalize_onnx_transpose_perms(onnx_path: str | Path) -> int:
    """Replace negative ONNX Transpose axes with their explicit equivalents.

    PyTorch's legacy ONNX exporter can emit permutations such as
    ``[0, -1, 1, 2]``.  ONNX Runtime accepts those in some versions, but
    MIGraphX requires a literal permutation of ``[0, rank)`` and rejects the
    graph during ``parse_onnx``.  Normalizing the axes preserves tensor
    semantics while making the cached ONNX artifact portable across runtimes.

    Returns the number of Transpose nodes updated.  Non-ONNX files are left
    untouched; the downstream parser will report the original format error.
    """
    onnx_path = Path(onnx_path)
    if not onnx_path.is_file():
        return 0

    try:
        import onnx
    except ImportError:
        return 0

    try:
        model = onnx.load(str(onnx_path), load_external_data=False)
    except Exception:  # noqa: BLE001 - build_migraphx_graph reports the authoritative parse error.
        return 0

    changed = 0
    for node in model.graph.node:
        if node.op_type != "Transpose":
            continue
        perm_attr = next((attribute for attribute in node.attribute if attribute.name == "perm"), None)
        if perm_attr is None or not perm_attr.ints:
            continue
        perm = [int(axis) for axis in perm_attr.ints]
        rank = len(perm)
        normalized = [axis + rank if axis < 0 else axis for axis in perm]
        if normalized == perm:
            continue
        if sorted(normalized) != list(range(rank)):
            raise ValueError(
                f"invalid ONNX Transpose permutation {perm} on node {node.name or '<unnamed>'}"
            )
        perm_attr.ints[:] = normalized
        changed += 1

    if changed:
        _atomic_save_onnx(model, onnx_path)
    return changed


def stabilize_onnx_attention_for_migraphx(onnx_path: str | Path) -> int:
    """Keep attention score MatMul and Softmax in FP32 for MIGraphX.

    The DepthPro2 exporter writes ``MatMul(Q, K.T) -> Softmax`` in the input
    dtype.  On high-contrast frames QK scores can exceed the FP16 maximum, so
    MIGraphX's Softmax receives infinities and produces NaNs.  ONNX Runtime's
    fused attention path happens to mask this, but the standalone MIGraphX
    graph cannot recover it.

    Cast the two score-MatMul inputs to FP32, run Softmax in FP32, then cast
    the probabilities back to the graph's original dtype.  This is algebraically
    equivalent while keeping the numerically sensitive section finite.

    Returns the number of attention blocks stabilized.
    """
    onnx_path = Path(onnx_path)
    if not onnx_path.is_file():
        return 0

    try:
        import onnx
        from onnx import TensorProto as tensor_proto
        from onnx import helper
    except ImportError:
        return 0

    try:
        with _onnx_working_directory(onnx_path):
            model = onnx.load(str(onnx_path), load_external_data=False)
    except Exception:  # noqa: BLE001 - the downstream parser reports malformed ONNX.
        return 0

    producers = {
        output_name: node
        for node in model.graph.node
        for output_name in node.output
    }
    score_matmul_outputs = {
        node.input[0]
        for node in model.graph.node
        if node.op_type == "Softmax"
        and not node.input[0].endswith("__d2s_score_fp32")
        and (producer := producers.get(node.input[0])) is not None
        and producer.op_type == "MatMul"
        and not producer.output[0].endswith("__d2s_score_fp32")
    }
    if not score_matmul_outputs:
        return 0

    try:
        with _onnx_working_directory(onnx_path):
            inferred = onnx.shape_inference.infer_shapes(model, strict_mode=False, data_prop=False)
        inferred_types = {
            value_info.name: int(value_info.type.tensor_type.elem_type)
            for value_info in inferred.graph.value_info
        }
    except Exception:  # noqa: BLE001 - type inference is optional; skip unsafe casts.
        inferred_types = {}

    softmax_output_types = {
        node.output[0]: inferred_types.get(node.output[0], tensor_proto.FLOAT16)
        for node in model.graph.node
        if node.op_type == "Softmax" and node.input[0] in score_matmul_outputs
    }
    float_types = {tensor_proto.FLOAT, tensor_proto.FLOAT16, tensor_proto.BFLOAT16}
    if not all(dtype in float_types for dtype in softmax_output_types.values()):
        return 0

    stabilized = 0
    nodes = []
    for node in model.graph.node:
        if node.op_type == "MatMul" and node.output[0] in score_matmul_outputs:
            original_output = node.output[0]
            left_name = f"{original_output}__d2s_q_fp32"
            right_name = f"{original_output}__d2s_k_fp32"
            score_name = f"{original_output}__d2s_score_fp32"
            nodes.append(
                helper.make_node(
                    "Cast",
                    [node.input[0]],
                    [left_name],
                    name=f"{original_output}__d2s_cast_q",
                    to=tensor_proto.FLOAT,
                )
            )
            nodes.append(
                helper.make_node(
                    "Cast",
                    [node.input[1]],
                    [right_name],
                    name=f"{original_output}__d2s_cast_k",
                    to=tensor_proto.FLOAT,
                )
            )
            node.input[0] = left_name
            node.input[1] = right_name
            node.output[0] = score_name
            nodes.append(node)
            stabilized += 1
        elif node.op_type == "Softmax" and node.input[0] in score_matmul_outputs:
            original_output = node.output[0]
            output_dtype = softmax_output_types[original_output]
            probability_name = f"{original_output}__d2s_softmax_fp32"
            node.input[0] = f"{node.input[0]}__d2s_score_fp32"
            node.output[0] = probability_name
            nodes.append(node)
            nodes.append(
                helper.make_node(
                    "Cast",
                    [probability_name],
                    [original_output],
                    name=f"{original_output}__d2s_cast_probabilities",
                    to=output_dtype,
                )
            )
        else:
            nodes.append(node)

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    with _onnx_working_directory(onnx_path):
        onnx.checker.check_model(model)
        _atomic_save_onnx(model, onnx_path)
    return stabilized


def stabilize_depthpro2_fp16_residual(onnx_path: str | Path) -> Path:
    """Move the DepthPro2 residual stream into a safe FP16 range.

    The large DepthPro2 presets contain LayerScale parameters whose products
    can exceed the FP16 maximum.  TensorRT may execute the otherwise-explicit
    FP32 residual casts in FP16 and turn those products into Inf/NaN.

    This transform applies an algebraically equivalent global scale to the
    encoder residual stream:

    * scale the initial token stream by ``scale``;
    * scale every encoder ``gamma_1``/``gamma_2`` by ``scale``;
    * divide the reassemble convolution weights by ``scale`` so the decoder
      receives the same feature magnitudes as before.

    LayerNorm is invariant to the residual scale, so the encoder computation is
    preserved while the largest FP16 intermediate is reduced by ``scale``.
    """
    source_path = Path(onnx_path)
    if not source_path.is_file():
        return source_path
    target_path = source_path.with_name(f"{source_path.stem}_fp16safe{source_path.suffix}")
    if target_path.is_file() and target_path.stat().st_mtime_ns >= source_path.stat().st_mtime_ns:
        return target_path

    try:
        import numpy as np
        import onnx
        from onnx import helper, numpy_helper
    except ImportError:
        return source_path

    model = onnx.load(str(source_path), load_external_data=False)
    marker = next(
        (node for node in model.graph.node if node.name == "D2SDepthPro2Fp16ResidualScale"),
        None,
    )
    if marker is not None:
        return source_path

    scale = np.float32(0.25)
    initializers: dict[str, object] = {}
    for initializer in model.graph.initializer:
        initializers[initializer.name] = numpy_helper.to_array(initializer)

    gamma_names = [
        name
        for name in initializers
        if name.startswith("model.encoder.blocks.")
        and (name.endswith(".gamma_1") or name.endswith(".gamma_2"))
    ]
    if not gamma_names:
        return source_path

    for name in gamma_names:
        value = initializers[name]
        initializers[name] = (value.astype(np.float32) * scale).astype(value.dtype)

    # Compensate the reassemble convolution weights for the scaled feature
    # taps. Biases remain unchanged because the input scale is moved into the
    # weights by the reciprocal factor.
    for node in model.graph.node:
        if node.op_type not in {"Conv", "ConvTranspose"} or "reassemble" not in node.name:
            continue
        if len(node.input) <= 1 or node.input[1] not in initializers:
            continue
        name = node.input[1]
        value = initializers[name]
        initializers[name] = (value.astype(np.float32) / scale).astype(value.dtype)

    replacement_initializers = []
    for initializer in model.graph.initializer:
        value = initializers.get(initializer.name)
        replacement_initializers.append(
            initializer
            if value is None
            else numpy_helper.from_array(value, name=initializer.name)
        )
    model.graph.ClearField("initializer")
    model.graph.initializer.extend(replacement_initializers)

    block_input = next(
        (
            node.input[0]
            for node in model.graph.node
            if node.name.endswith("/blocks.0/norm1/LayerNormalization")
        ),
        None,
    )
    if block_input is None:
        return source_path
    producer_index = next(
        (index for index, node in enumerate(model.graph.node) if block_input in node.output),
        None,
    )
    if producer_index is None:
        return source_path

    scale_name = "d2s_depthpro2_fp16_residual_scale"
    scaled_input = f"{block_input}__d2s_fp16safe"
    model.graph.initializer.append(
        numpy_helper.from_array(np.asarray([scale], dtype=np.float32), name=scale_name)
    )
    model.graph.node.insert(
        producer_index + 1,
        helper.make_node(
            "Mul",
            [block_input, scale_name],
            [scaled_input],
            name="D2SDepthPro2Fp16ResidualScale",
        ),
    )
    for node in model.graph.node:
        if node.name == "D2SDepthPro2Fp16ResidualScale":
            continue
        for index, value in enumerate(node.input):
            if value == block_input:
                node.input[index] = scaled_input

    onnx.checker.check_model(model)
    temporary_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.tmp")
    try:
        onnx.save(model, str(temporary_path))
        os.replace(temporary_path, target_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return target_path


def stabilize_onnx_attention_fp16(onnx_path: str | Path) -> Path:
    """Create an FP16-safe ONNX copy with attention scores computed in FP32.

    The copy stays in the source directory so external-data references remain
    valid. When the source is already stabilized, the source is returned and no
    duplicate artifact is left behind.
    """
    source_path = Path(onnx_path)
    if not source_path.is_file():
        return source_path
    target_path = source_path.with_name(f"{source_path.stem}_attnfp32{source_path.suffix}")
    if target_path.is_file() and target_path.stat().st_mtime_ns >= source_path.stat().st_mtime_ns:
        return target_path

    shutil.copy2(source_path, target_path)
    try:
        stabilized = stabilize_onnx_attention_for_migraphx(target_path)
    except Exception:
        target_path.unlink(missing_ok=True)
        raise
    if stabilized == 0:
        target_path.unlink(missing_ok=True)
        return source_path
    return target_path


__all__ = [
    "normalize_onnx_transpose_perms",
    "stabilize_depthpro2_fp16_residual",
    "stabilize_onnx_attention_for_migraphx",
    "stabilize_onnx_attention_fp16",
]
