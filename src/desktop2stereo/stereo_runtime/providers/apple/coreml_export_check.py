"""Proof that a Core ML export reproduces its PyTorch source before it is used."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

_SCHEMA = 1


def export_matches_source(
    model_path: Path,
    model_id: str,
    inputs: list[dict[str, Any]],
    reference: Callable[[], list],
    compute_units: str,
    *,
    recheck: bool = False,
) -> bool:
    """Compare normalized depth from ``model_path`` with the source model, once.

    The limits are those of the Neural Engine layout and the quantized weights.
    """
    from stereo_runtime.depth_provider import _postprocess_model_depth

    from .coreml_quantization import _load_model, _predict_many, compare_depth_outputs

    verdict = model_path.with_name(f"{model_path.stem}.check.json")
    try:
        stored = {} if recheck else json.loads(verdict.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        stored = {}
    if stored.get("schema") == _SCHEMA and stored.get("compute_units") == compute_units:
        return bool(stored.get("passed"))

    print("[CoreML] checking the export against PyTorch...", flush=True)
    outputs, _ms = _predict_many(_load_model(model_path, compute_units), inputs)
    record: dict[str, Any] = {"schema": _SCHEMA, "compute_units": compute_units, "passed": False}
    scores = []
    for expected, output in zip(reference(), outputs):
        actual = torch.from_numpy(output).float()
        if not torch.isfinite(actual).all():
            break
        a = _postprocess_model_depth(expected, model_id, validate=False)
        b = _postprocess_model_depth(actual, model_id, validate=False)
        scores.append(compare_depth_outputs(a.numpy(), b.numpy()))
    if len(scores) == len(inputs):
        record.update(
            normalized_rmse=max(item.normalized_rmse for item in scores),
            normalized_p95=max(item.normalized_p95_abs_error for item in scores),
            correlation=min(item.correlation for item in scores),
        )
        record["passed"] = bool(
            record["normalized_rmse"] <= 0.03
            and record["normalized_p95"] <= 0.06
            and record["correlation"] >= 0.995
        )
    verdict.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(
        f"[CoreML] export {'accepted' if record['passed'] else 'rejected, using PyTorch MPS'}: "
        f"normalized RMSE {record.get('normalized_rmse', float('nan')):.4f}",
        flush=True,
    )
    return record["passed"]


__all__ = ["export_matches_source"]
