from __future__ import annotations

import sys
import types

import numpy as np
import onnx
import stereo_runtime.providers.amd.migraphx as migraphx_provider
from onnx import TensorProto, helper, numpy_helper
from stereo_runtime.onnx_compat import (
    normalize_onnx_transpose_perms,
    stabilize_onnx_attention_for_migraphx,
)


def _write_transpose_model(path, perm):
    graph = helper.make_graph(
        [helper.make_node("Transpose", ["input"], ["output"], perm=perm)],
        "transpose-test",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 2, 2])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2, 2, 3])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save(model, str(path))


def test_normalize_onnx_transpose_perms_rewrites_negative_axes(tmp_path):
    path = tmp_path / "negative-perm.onnx"
    _write_transpose_model(path, [0, -1, 1, 2])

    assert normalize_onnx_transpose_perms(path) == 1
    model = onnx.load(str(path), load_external_data=False)
    perm = next(attribute for attribute in model.graph.node[0].attribute if attribute.name == "perm")
    assert list(perm.ints) == [0, 3, 1, 2]
    onnx.checker.check_model(model)

    assert normalize_onnx_transpose_perms(path) == 0


def test_normalize_onnx_transpose_perms_rejects_invalid_axes(tmp_path):
    path = tmp_path / "invalid-perm.onnx"
    _write_transpose_model(path, [0, -1, 1, 1])

    try:
        normalize_onnx_transpose_perms(path)
    except ValueError as exc:
        assert "invalid ONNX Transpose permutation" in str(exc)
    else:
        raise AssertionError("expected invalid Transpose permutation to be rejected")


def test_migraphx_build_normalizes_cached_onnx_before_parse(monkeypatch, tmp_path):
    path = tmp_path / "model.onnx"
    graph_path = tmp_path / "model.mgx"
    _write_transpose_model(path, [0, -1, 1, 2])
    observed_perms = []

    class Program:
        def compile(self, target, offload_copy=False):
            pass

    def parse_onnx(candidate):
        model = onnx.load(candidate, load_external_data=False)
        perm = next(attribute for attribute in model.graph.node[0].attribute if attribute.name == "perm")
        observed_perms.append(list(perm.ints))
        return Program()

    fake_mx = types.SimpleNamespace(
        parse_onnx=parse_onnx,
        get_target=lambda name: name,
        autocast_fp8=lambda program: None,
        quantize_fp16=lambda program: None,
        save=lambda program, candidate: None,
    )
    monkeypatch.setitem(sys.modules, "migraphx", fake_mx)

    migraphx_provider.build_migraphx_graph(path, graph_path, fp8=False)

    assert observed_perms == [[0, 3, 1, 2]]


def test_stabilize_onnx_attention_runs_score_matmul_and_softmax_in_fp32(tmp_path):
    path = tmp_path / "attention.onnx"
    weight = numpy_helper.from_array(
        np.ones((4, 3), dtype="float16"),
        "weight",
    )
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["input", "weight"], ["scores"]),
            helper.make_node("Softmax", ["scores"], ["probabilities"], axis=-1),
        ],
        "attention-test",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT16, [1, 2, 4])],
        [helper.make_tensor_value_info("probabilities", TensorProto.FLOAT16, [1, 2, 3])],
        [weight],
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), str(path))

    assert stabilize_onnx_attention_for_migraphx(path) == 1
    model = onnx.load(str(path), load_external_data=False)
    matmul = next(node for node in model.graph.node if node.op_type == "MatMul")
    softmax = next(node for node in model.graph.node if node.op_type == "Softmax")
    casts = [node for node in model.graph.node if node.op_type == "Cast"]

    assert matmul.output[0].endswith("__d2s_score_fp32")
    assert softmax.input[0] == matmul.output[0]
    assert len(casts) == 3
    assert stabilize_onnx_attention_for_migraphx(path) == 0
