from __future__ import annotations

import numpy as np


def _matmul_source(tmp_path):
    import pytest

    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    rng = np.random.default_rng(7)
    weight = rng.normal(size=(64, 96)).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["input", "weight"], ["output"])],
        "tiny_int4_matmul",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 64])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [2, 96])],
        [helper.make_tensor("weight", TensorProto.FLOAT, [64, 96], weight.reshape(-1).tolist())],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 22)], ir_version=10)
    source = tmp_path / "tiny_fp32_matmul.onnx"
    onnx.save(model, source)
    return onnx, source


def _conv_source(tmp_path):
    import pytest

    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    rng = np.random.default_rng(11)
    weight = rng.normal(size=(4, 3, 3, 3)).astype(np.float32)
    bias = np.zeros((4,), dtype=np.float32)
    graph = helper.make_graph(
        [helper.make_node("Conv", ["input", "weight", "bias"], ["output"], pads=[1, 1, 1, 1])],
        "tiny_int4_conv",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4, 8, 8])],
        [
            helper.make_tensor("weight", TensorProto.FLOAT, [4, 3, 3, 3], weight.reshape(-1).tolist()),
            helper.make_tensor("bias", TensorProto.FLOAT, [4], bias.tolist()),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 22)], ir_version=10)
    source = tmp_path / "tiny_fp32_conv.onnx"
    onnx.save(model, source)
    return onnx, source


def test_migraphx_int4_graph_uses_packed_weights_and_block_scales(tmp_path):
    onnx, source = _matmul_source(tmp_path)
    from stereo_runtime.migraphx_lowbit_quantization import quantize_onnx_int4_for_migraphx

    target = tmp_path / "tiny_int4_matmul.onnx"
    quantize_onnx_int4_for_migraphx(source, target)
    model = onnx.load(str(target))
    onnx.checker.check_model(model)

    initializers = {item.name: item for item in model.graph.initializer}
    int4_weights = [
        item for item in initializers.values() if list(item.dims) == [64, 96]
    ]
    assert len(int4_weights) == 1
    assert int4_weights[0].data_type == onnx.TensorProto.UINT4
    assert len(int4_weights[0].raw_data) == 64 * 96 // 2

    dequant = [node for node in model.graph.node if node.op_type == "DequantizeLinear"]
    assert len(dequant) == 1
    assert len(dequant[0].input) == 3
    attributes = {attribute.name: onnx.helper.get_attribute_value(attribute) for attribute in dequant[0].attribute}
    assert attributes["axis"] == 0
    assert attributes["block_size"] == 32
    scale_name = dequant[0].input[1]
    zero_name = dequant[0].input[2]
    assert list(initializers[scale_name].dims) == [2, 96]
    assert initializers[zero_name].data_type == onnx.TensorProto.UINT4
    assert list(initializers[zero_name].dims) == [2, 96]
    assert model.graph.output[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT


def test_migraphx_int4_requires_dense_weights_and_keeps_conv_floating(tmp_path):
    import pytest

    _onnx, source = _conv_source(tmp_path)
    from stereo_runtime.migraphx_lowbit_quantization import (
        LowBitQuantizationUnavailableError,
        quantize_onnx_int4_for_migraphx,
    )

    with pytest.raises(LowBitQuantizationUnavailableError, match="no eligible static"):
        quantize_onnx_int4_for_migraphx(source, tmp_path / "tiny_int4_conv.onnx")


def test_migraphx_mxfp4_graph_emits_block_qdq_ops(tmp_path):
    onnx, source = _matmul_source(tmp_path)
    from stereo_runtime.migraphx_lowbit_quantization import quantize_onnx_mxfp4_for_migraphx

    target = tmp_path / "tiny_mxfp4_matmul.onnx"
    quantize_onnx_mxfp4_for_migraphx(source, target)
    model = onnx.load(str(target))

    op_types = [node.op_type for node in model.graph.node]
    assert op_types == ["DynamicScale", "QuantizeLinear", "DequantizeLinear", "MatMul"]
    quantize = next(node for node in model.graph.node if node.op_type == "QuantizeLinear")
    attributes = {attribute.name: onnx.helper.get_attribute_value(attribute) for attribute in quantize.attribute}
    assert attributes["axis"] == 0
    assert attributes["block_size"] == 32
    assert attributes["output_dtype"] == int(onnx.TensorProto.FLOAT4E2M1)
    assert any(opset.domain in {"", "ai.onnx"} and opset.version >= 24 for opset in model.opset_import)
