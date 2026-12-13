from __future__ import annotations

import importlib.util
from pathlib import Path


def _benchmark_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "benchmark" / "bench_depth_precision_matrix.py"
    spec = importlib.util.spec_from_file_location("bench_depth_precision_matrix_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _row(*, precision: str, fps: float, status: str = "ok") -> dict:
    return {
        "precision": precision,
        "status": status,
        "fps": fps,
        "p95_ms": 10.0,
        "quality_pass": True,
        "finite": True,
        "nonfinite_count": 0,
        "zero_count": 0,
        "precision_label_pass": True,
        "gpu_only": True,
        "spearman": 0.999,
        "normalized_mae": 0.002,
        "boundary_f1": 0.99,
    }


def test_accelerated_mode_requires_valid_gpu_output_and_faster_than_fp16():
    benchmark = _benchmark_module()
    baseline = _row(precision="fp16", fps=100.0)

    assert benchmark._accelerated_mode_passes(_row(precision="int8", fps=111.0), baseline)
    assert not benchmark._accelerated_mode_passes(_row(precision="int8", fps=109.0), baseline)
    assert not benchmark._accelerated_mode_passes(_row(precision="int8", fps=120.0, status="quality_failed"), baseline)


def test_acceptance_resolution_is_model_specific():
    benchmark = _benchmark_module()
    assert benchmark.long_edge_for_model("DA3-LARGE", 518) == 504
    assert benchmark.long_edge_for_model("DA3MONO-LARGE", 518) == 504
    assert benchmark.long_edge_for_model("Distill-Any-Depth-Large", 518) == 512
    assert benchmark.long_edge_for_model("DepthPro2-L", 518) == 512
    assert benchmark.long_edge_for_model("FlashDepth-L", 518) == 512
    assert benchmark.long_edge_for_model("unmapped-model", 518) == 518


def test_fastest_qualified_quantized_mode_wins_with_fp16_fallback():
    benchmark = _benchmark_module()
    rows = [
        {"platform": "nvidia", "model": "DA3-LARGE", **_row(precision="fp16", fps=100.0)},
        {"platform": "nvidia", "model": "DA3-LARGE", **_row(precision="int8", fps=120.0)},
        {"platform": "nvidia", "model": "DA3-LARGE", **_row(precision="fp8", fps=130.0)},
    ]
    winner = benchmark._winner_for_model("nvidia", "DA3-LARGE", rows)
    assert winner["winner"] == "fp8"
    assert winner["qualified_precisions"] == ["fp8", "int8"]
    assert benchmark._winner_for_model("nvidia", "missing", rows)["winner"] == "fp16"


def test_acceptance_ledger_marks_slower_quantized_mode_as_rejected():
    benchmark = _benchmark_module()
    rows = [
        {
            "platform": "nvidia",
            "model": "DA3-BASE",
            **_row(precision="fp16", fps=100.0),
        },
        {
            "platform": "nvidia",
            "model": "DA3-BASE",
            **_row(precision="int8", fps=90.0),
        },
    ]

    focus = benchmark._acceptance_focus_rows(rows)

    assert len(focus) == 1
    assert focus[0]["int8"] == "slower"
    assert focus[0]["nvfp4"] == "n/a"
    assert focus[0]["accelerated_passed"] is False
