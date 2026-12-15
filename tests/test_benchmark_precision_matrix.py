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


def _row(*, precision: str, fps: float, status: str = "ok", detail_noise_ratio: float = 0.05) -> dict:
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
        "detail_noise_ratio": detail_noise_ratio,
    }


def test_accelerated_mode_requires_valid_gpu_output_and_faster_than_fp16():
    benchmark = _benchmark_module()
    baseline = _row(precision="fp16", fps=100.0)

    assert benchmark._accelerated_mode_passes(_row(precision="int8", fps=111.0), baseline)
    assert not benchmark._accelerated_mode_passes(_row(precision="int8", fps=109.0), baseline)
    assert not benchmark._accelerated_mode_passes(_row(precision="int8", fps=120.0, status="quality_failed"), baseline)


def test_resume_does_not_retry_terminal_failures_without_force_rebuild():
    benchmark = _benchmark_module()

    for status in ("ok", "unsupported", "failed", "quality_failed", "unavailable"):
        assert benchmark._resume_mode_complete({"status": status}, retry_terminal_failures=False)
    assert not benchmark._resume_mode_complete({"status": "failed"}, retry_terminal_failures=True)
    assert not benchmark._resume_mode_complete({"status": "planned"}, retry_terminal_failures=False)


def test_quality_reference_prefers_fp32_but_uses_fp16_as_speed_baseline():
    benchmark = _benchmark_module()
    fp32 = [object()]
    fp16 = [object()]

    assert benchmark._select_quality_reference(fp32, fp16) == (fp32, "fp32")
    assert benchmark._select_quality_reference([], fp16) == (fp16, "fp16")
    assert benchmark._select_quality_reference([], []) == ([], None)


def test_requested_size_uses_official_square_for_depthpro_large_only():
    benchmark = _benchmark_module()

    assert benchmark.requested_size(1536, "apple/DepthPro-hf") == (1536, 1536)
    assert benchmark.requested_size(518, "lc700x/DepthPro2") == (294, 518)
    assert benchmark.requested_size(518, "depth-anything/Depth-Anything-V2-Base-hf") == (294, 518)


def test_runtime_profile_keeps_only_production_approved_modes():
    benchmark = _benchmark_module()
    state = {
        "_platform": "nvidia",
        "environment": {
            "gpu": "Test GPU",
            "torch": "2.11.0+cu128",
            "torch_cuda": "12.8",
            "torch_hip": None,
            "tensorrt": "10.14.1",
            "gpu_capability": (12, 0),
        },
        "benchmark_config": {
            "implementation_sha256": "a" * 64,
            "warmup": 10,
            "measured_iterations": 50,
        },
    }
    rows = [
        {
            "platform": "nvidia",
            "model": "Model-A",
            "family": "example-family",
            "long_edge": 518,
            **_row(precision="fp16", fps=100.0),
        },
        {
            "platform": "nvidia",
            "model": "Model-A",
            "family": "example-family",
            "long_edge": 518,
            **_row(precision="fp32", fps=75.0),
        },
        {
            "platform": "nvidia",
            "model": "Model-A",
            "family": "example-family",
            "long_edge": 518,
            **_row(precision="int8", fps=90.0),
        },
        {
            "platform": "nvidia",
            "model": "Model-A",
            "family": "example-family",
            "long_edge": 518,
            **_row(precision="fp8", fps=120.0),
        },
        {
            "platform": "nvidia",
            "model": "Model-A",
            "family": "example-family",
            "long_edge": 518,
            **_row(precision="nvfp4", fps=125.0, detail_noise_ratio=0.36),
        },
        {
            "platform": "nvidia",
            "model": "Model-A",
            "family": "example-family",
            "long_edge": 518,
            **_row(precision="mxfp4", fps=130.0),
        },
        {
            "platform": "nvidia",
            "model": "Model-B",
            "family": "example-family",
            "long_edge": 518,
            **_row(precision="fp16", fps=100.0),
        },
        {
            "platform": "nvidia",
            "model": "Model-B",
            "family": "example-family",
            "long_edge": 518,
            **_row(precision="int8", fps=80.0),
        },
    ]

    profile = benchmark._runtime_validation_profile([state], rows)

    models = profile["platforms"]["nvidia"]["sm_120"]["models"]
    assert set(models) == {"Model-A"}
    assert set(models["Model-A"]) == {"family", "long_edge", "fingerprint", "fp16", "fp8"}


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
