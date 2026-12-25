"""Neural Engine layout for transformer depth models before Core ML conversion.

Follows Apple's ANE transformer guidance: tokens as (B, C, 1, S), 1x1
convolutions instead of linear layers and one attention product per head. The
weights are unchanged. DINOv2 blocks are recognised by their structure, so one
rewrite serves every family built on them (Depth Anything, Distill-Any-Depth,
DPT-DINOv2). Each model keeps the new layout only if it passes the gate in
``select_ane_layout``; otherwise today's export is used.
"""

from __future__ import annotations

import copy
import json
import os
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from types import MethodType
from typing import Any

import torch
from torch import nn


class _ChannelNorm(nn.Module):
    """``nn.LayerNorm`` applied to the channel axis of (B, C, 1, S)."""

    def __init__(self, norm: nn.LayerNorm) -> None:
        super().__init__()
        self.channels = int(norm.normalized_shape[0])
        self.weight = norm.weight
        self.bias = norm.bias
        self.eps = float(norm.eps)

    def forward(self, x):
        return torch.nn.functional.layer_norm(
            x.transpose(1, 3), (self.channels,), self.weight, self.bias, self.eps
        ).transpose(1, 3)


def _conv(weight: torch.Tensor, bias: torch.Tensor | None) -> nn.Conv2d:
    outputs, inputs = weight.shape
    layer = nn.Conv2d(inputs, outputs, 1, bias=bias is not None)
    layer.weight = nn.Parameter(weight.detach().clone()[:, :, None, None], requires_grad=False)
    if bias is not None:
        layer.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)
    return layer


def _scale(value: torch.Tensor | None) -> torch.Tensor | None:
    return None if value is None else value.detach().clone()[None, :, None, None]


class _AneBlock(nn.Module):
    """Pre-norm transformer block on (B, C, 1, S)."""

    def __init__(
        self, *, norm1, norm2, query, key, value, project, fc1, act, fc2, heads, scale1, scale2
    ) -> None:
        super().__init__()
        self.norm1 = _ChannelNorm(norm1)
        self.norm2 = _ChannelNorm(norm2)
        self.query, self.key, self.value, self.project = query, key, value, project
        self.fc1, self.act, self.fc2 = fc1, act, fc2
        self.head_size = int(norm1.normalized_shape[0]) // int(heads)
        self.register_buffer("scale1", _scale(scale1))
        self.register_buffer("scale2", _scale(scale2))

    def _attention(self, x):
        # The scale 1/sqrt(d) is split over query and key so that neither the
        # inputs nor the product grows large in Float16.
        factor = self.head_size ** -0.25
        queries = (self.query(x) * factor).split(self.head_size, dim=1)
        keys = (self.key(x) * factor).transpose(1, 3).split(self.head_size, dim=3)
        values = self.value(x).split(self.head_size, dim=1)
        heads = [
            torch.einsum("bkhq,bchk->bchq", torch.einsum("bchq,bkhc->bkhq", q, k).softmax(dim=1), v)
            for q, k, v in zip(queries, keys, values)
        ]
        return self.project(torch.cat(heads, dim=1))

    def forward(self, tokens):
        x = tokens.transpose(1, 2).unsqueeze(2)
        update = self._attention(self.norm1(x))
        x = x + (update if self.scale1 is None else update * self.scale1)
        update = self.fc2(self.act(self.fc1(self.norm2(x))))
        x = x + (update if self.scale2 is None else update * self.scale2)
        return x.squeeze(2).transpose(1, 2)


def _hf_block(block: nn.Module) -> _AneBlock | None:
    """Hugging Face DINOv2 layer (Depth Anything, Distill-Any-Depth, DPT-DINOv2)."""
    attention = getattr(block, "attention", None)
    inner = getattr(attention, "attention", None)
    mlp = getattr(block, "mlp", None)
    parts = [getattr(inner, name, None) for name in ("query", "key", "value")]
    parts += [getattr(getattr(attention, "output", None), "dense", None)]
    parts += [getattr(mlp, "fc1", None), getattr(mlp, "fc2", None)]
    norms = [getattr(block, name, None) for name in ("norm1", "norm2")]
    if not all(isinstance(part, nn.Linear) for part in parts) or not all(
        isinstance(norm, nn.LayerNorm) for norm in norms
    ):
        return None
    scales = [getattr(getattr(block, name, None), "lambda1", None) for name in ("layer_scale1", "layer_scale2")]
    query, key, value, project, fc1, fc2 = (_conv(part.weight, part.bias) for part in parts)
    return _AneBlock(
        norm1=norms[0], norm2=norms[1], query=query, key=key, value=value, project=project,
        fc1=fc1, act=mlp.activation, fc2=fc2, heads=inner.num_attention_heads,
        scale1=scales[0], scale2=scales[1],
    )


def _forward(block, tokens, *args, **kwargs):
    # Masks, position tables and nested-tensor lists go to the original code.
    if not isinstance(tokens, torch.Tensor) or any(value is not None for value in (*args, *kwargs.values())):
        return block._d2s_original_forward(tokens, *args, **kwargs)
    return block._d2s_ane(tokens)


def rewrite_for_ane(model: nn.Module) -> tuple[nn.Module, int]:
    """Return a copy of ``model`` with every recognised block rewritten, and the count.

    The block objects stay in place, so hooks that collect hidden states by the
    block's class keep working.
    """
    model = copy.deepcopy(model)
    count = 0
    for block in list(model.modules()):
        replacement = _hf_block(block)
        if replacement is None:
            continue
        block._d2s_original_forward = block.forward
        block._d2s_ane = replacement.eval()
        block.forward = MethodType(_forward, block)
        count += 1
    return model, count


_SCHEMA = 3
_MIN_SPEEDUP = 1.25


def ane_layout_enabled(compute_units: str) -> bool:
    """The layout only pays off where Core ML may use the Neural Engine."""
    requested = str(os.environ.get("D2S_COREML_ANE_LAYOUT", "1")).strip().lower()
    return requested not in {"0", "false", "no", "off"} and compute_units in {"all", "ane"}


def _latency_ms(model, sample: dict[str, Any], *, warmup: int = 3, runs: int = 15) -> float:
    for _ in range(warmup):
        model.predict(sample)
    timings = []
    for _ in range(runs):
        started = time.perf_counter()
        model.predict(sample)
        timings.append(time.perf_counter() - started)
    return statistics.median(timings) * 1000.0


def _evaluate(reference, baseline_path: Path, candidate_path: Path, inputs, compute_units: str) -> dict[str, Any]:
    from .coreml_quantization import (
        _load_model,
        _predict_many,
        compare_depth_outputs,
        inspect_depth_output,
    )

    baseline_ms = _latency_ms(_load_model(baseline_path, compute_units), inputs[0])
    candidate = _load_model(candidate_path, compute_units)
    candidate_ms = _latency_ms(candidate, inputs[0])
    outputs, _ms = _predict_many(candidate, inputs)
    checks = [inspect_depth_output(value) for value in outputs]
    source = [inspect_depth_output(value) for value in reference]
    scores = [compare_depth_outputs(expected.reshape(actual.shape), actual)
              for expected, actual in zip(reference, outputs)]
    metrics = {
        "finite": all(item.finite for item in checks),
        # Zeros the source model does not produce mean lost or clipped values.
        "extra_zero_ratio": max(s.nonzero_ratio - c.nonzero_ratio for s, c in zip(source, checks)),
        "normalized_rmse": max(item.normalized_rmse for item in scores),
        "normalized_p95": max(item.normalized_p95_abs_error for item in scores),
        "correlation": min(item.correlation for item in scores),
        "baseline_ms": baseline_ms,
        "candidate_ms": candidate_ms,
    }
    # The accuracy limits are those of the optional quantized weights.
    metrics["selected"] = bool(
        metrics["finite"]
        and metrics["extra_zero_ratio"] <= 0.01
        and metrics["normalized_rmse"] <= 0.03
        and metrics["normalized_p95"] <= 0.06
        and metrics["correlation"] >= 0.995
        and candidate_ms * _MIN_SPEEDUP <= baseline_ms
    )
    return metrics


def select_ane_layout(
    baseline_path: Path,
    *,
    load_model: Callable[[], nn.Module],
    export: Callable[[nn.Module, Path], None],
    run_source: Callable[[nn.Module, dict[str, Any]], Any],
    inputs: list[dict[str, Any]],
    compute_units: str,
    recompile: bool = False,
) -> Path:
    """Return the Core ML package to run: the ANE layout if it passes, else ``baseline_path``.

    The verdict is stored beside the package, so a model is converted and measured once.
    """
    if not ane_layout_enabled(compute_units):
        return baseline_path
    candidate = baseline_path.with_name(f"{baseline_path.stem}.ane.mlpackage")
    verdict = baseline_path.with_name(f"{baseline_path.stem}.ane.json")
    # One verdict per compute-unit setting: video files and screen capture use
    # different ones, and switching between them must not convert again.
    try:
        stored = {} if recompile else json.loads(verdict.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        stored = {}
    if stored.get("schema") != _SCHEMA:
        stored = {"schema": _SCHEMA, "units": {}}
    previous = stored["units"].get(compute_units)
    if previous is not None:
        if not previous.get("selected"):
            return baseline_path
        if candidate.is_dir():
            return candidate
    record: dict[str, Any] = {"selected": False}
    source = load_model()
    model, blocks = rewrite_for_ane(source)
    record["blocks"] = blocks
    if blocks:
        print(f"[CoreML] testing the Neural Engine layout ({blocks} blocks)...", flush=True)
        reference = [run_source(source, sample) for sample in inputs]
        if recompile or not candidate.is_dir():
            # Freezing this graph on MPS fails inside PyTorch's conv folding pass.
            export(model.cpu(), candidate)
        record.update(_evaluate(reference, baseline_path, candidate, inputs, compute_units))
        print(
            f"[CoreML] Neural Engine layout {'selected' if record['selected'] else 'rejected'}: "
            f"{record['baseline_ms']:.1f} -> {record['candidate_ms']:.1f} ms, "
            f"normalized RMSE {record['normalized_rmse']:.4f}, finite={record['finite']}",
            flush=True,
        )
    stored["units"][compute_units] = record
    verdict.write_text(json.dumps(stored, indent=2) + "\n", encoding="utf-8")
    return candidate if record["selected"] else baseline_path


__all__ = ["ane_layout_enabled", "rewrite_for_ane", "select_ane_layout"]
