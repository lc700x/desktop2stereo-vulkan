from __future__ import annotations

import json
from pathlib import Path

from stereo_runtime.gpu_capabilities import GpuComputeProfile
from stereo_runtime.precision_validation import DEFAULT_PROFILE_PATH, precision_validation


def _profile() -> GpuComputeProfile:
    return GpuComputeProfile(
        vendor="nvidia",
        architecture="blackwell",
        arch_token="sm_120",
        device_name="Test GPU",
        device_index=0,
        runtime="cuda",
        hardware_precisions=("fp32", "fp16", "int8", "fp8", "nvfp4", "int4"),
    )


def _fingerprint() -> dict:
    return {
        "vendor": "nvidia",
        "arch_token": "sm_120",
        "device_name": "Test GPU",
        "torch_version": "2.11.0+cu128",
        "torch_cuda": "12.8",
        "torch_hip": None,
        "backend": "tensorrt_native",
        "accelerator": "tensorrt",
        "accelerator_version": "10.14.1",
        "implementation_sha256": "a" * 64,
    }


def _candidate(
    *,
    fps: float = 160.0,
    p95_ms: float = 9.0,
    spearman: float = 0.999,
    normalized_mae: float = 0.002,
    boundary_f1: float = 0.99,
    detail_noise_ratio: float | None = 0.1,
    quality_pass: bool = True,
    finite: bool = True,
    zero_free: bool = True,
    precision_label_pass: bool = True,
    gpu_only: bool = True,
) -> dict:
    return {
        "status": "ok",
        "fps": fps,
        "mean_ms": 1000.0 / fps,
        "p95_ms": p95_ms,
        "quality_pass": quality_pass,
        "finite": finite,
        "zero_free": zero_free,
        "precision_label_pass": precision_label_pass,
        "gpu_only": gpu_only,
        "spearman": spearman,
        "normalized_mae": normalized_mae,
        "normalized_rmse": normalized_mae * 1.2,
        "boundary_f1": boundary_f1,
        "detail_noise_ratio": detail_noise_ratio,
        "artifact_path": "model_int8_294x518.trt",
        "artifact_size_bytes": 123456,
    }


def _write_profile(
    tmp_path: Path,
    monkeypatch,
    *,
    mode: str,
    candidate: dict,
    include_fingerprint: bool = True,
) -> None:
    import stereo_runtime.precision_validation as validation_module

    model_entry = {
        "long_edge": 518,
        "fingerprint": _fingerprint(),
        "fp16": {
            "status": "ok",
            "fps": 100.0,
            "mean_ms": 10.0,
            "p95_ms": 10.0,
            "quality_pass": True,
            "finite": True,
            "zero_free": True,
            "precision_label_pass": True,
            "gpu_only": True,
        },
        mode: candidate,
    }
    if not include_fingerprint:
        model_entry.pop("fingerprint")
    profile_path = tmp_path / f"precision-{mode}.json"
    profile_path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "platforms": {
                    "nvidia": {
                        "sm_120": {
                            "models": {
                                "model-a": model_entry,
                            }
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("D2S_PRECISION_VALIDATION_FILE", str(profile_path))
    monkeypatch.setattr(validation_module, "_runtime_fingerprint", lambda *_args: _fingerprint())


def test_measured_slower_quantization_is_rejected(tmp_path, monkeypatch):
    _write_profile(
        tmp_path,
        monkeypatch,
        mode="int8",
        candidate=_candidate(fps=80.0, p95_ms=12.0),
    )

    decision = precision_validation(
        _profile(),
        model_name="model-a",
        mode="int8",
        backend="tensorrt_native",
        long_edge=518,
    )

    assert decision is not None
    assert decision.available is False
    assert "Experimental" not in decision.reason
    assert "FPS ratio" in decision.reason


def test_measured_faster_quantization_is_accepted_with_strict_metrics(tmp_path, monkeypatch):
    _write_profile(tmp_path, monkeypatch, mode="int8", candidate=_candidate())

    decision = precision_validation(
        _profile(),
        model_name="model-a",
        mode="int8",
        backend="tensorrt_native",
        long_edge=518,
    )

    assert decision is not None
    assert decision.available is True
    assert decision.classification == "Model-specific"
    assert "1.60x FP16 FPS" in decision.reason


def test_fp8_is_classified_recommended_when_it_passes(tmp_path, monkeypatch):
    _write_profile(tmp_path, monkeypatch, mode="fp8", candidate=_candidate())

    decision = precision_validation(
        _profile(),
        model_name="model-a",
        mode="fp8",
        backend="tensorrt_native",
        long_edge=518,
    )

    assert decision is not None
    assert decision.available is True
    assert decision.classification == "Recommended"


def test_boundary_f1_regression_rejects_zipdepth_style_int8(tmp_path, monkeypatch):
    _write_profile(
        tmp_path,
        monkeypatch,
        mode="int8",
        candidate=_candidate(spearman=0.63, normalized_mae=0.12, boundary_f1=0.24),
    )

    decision = precision_validation(
        _profile(),
        model_name="model-a",
        mode="int8",
        backend="tensorrt_native",
        long_edge=518,
    )

    assert decision is not None
    assert decision.available is False
    assert "Spearman" in decision.reason
    assert "boundary F1" in decision.reason


def test_missing_fingerprint_fails_closed(tmp_path, monkeypatch):
    _write_profile(
        tmp_path,
        monkeypatch,
        mode="fp8",
        candidate=_candidate(),
        include_fingerprint=False,
    )

    decision = precision_validation(
        _profile(),
        model_name="model-a",
        mode="fp8",
        backend="tensorrt_native",
        long_edge=518,
    )

    assert decision is not None
    assert decision.available is False
    assert "fingerprint" in decision.reason


def test_p95_and_production_labels_are_required(tmp_path, monkeypatch):
    _write_profile(
        tmp_path,
        monkeypatch,
        mode="nvfp4",
        candidate=_candidate(p95_ms=12.0, precision_label_pass=False),
    )

    decision = precision_validation(
        _profile(),
        model_name="model-a",
        mode="nvfp4",
        backend="tensorrt_native",
        long_edge=518,
    )

    assert decision is not None
    assert decision.available is False
    assert "P95 latency ratio" in decision.reason
    assert "requested precision" in decision.reason


def test_missing_or_excessive_detail_noise_ratio_is_rejected(tmp_path, monkeypatch):
    missing_dir = tmp_path / "missing-noise"
    missing_dir.mkdir()
    _write_profile(
        missing_dir,
        monkeypatch,
        mode="fp8",
        candidate=_candidate(detail_noise_ratio=None),
    )

    missing = precision_validation(
        _profile(),
        model_name="model-a",
        mode="fp8",
        backend="tensorrt_native",
        long_edge=518,
    )

    assert missing is not None
    assert missing.available is False
    assert "detail noise ratio is missing" in missing.reason

    excessive_dir = tmp_path / "excessive-noise"
    excessive_dir.mkdir()
    _write_profile(
        excessive_dir,
        monkeypatch,
        mode="fp8",
        candidate=_candidate(detail_noise_ratio=0.26),
    )

    excessive = precision_validation(
        _profile(),
        model_name="model-a",
        mode="fp8",
        backend="tensorrt_native",
        long_edge=518,
    )

    assert excessive is not None
    assert excessive.available is False
    assert "detail noise ratio" in excessive.reason


def test_bundled_profile_contains_only_production_approved_quantized_modes():
    profile = json.loads(DEFAULT_PROFILE_PATH.read_text(encoding="utf-8"))
    quantized = {"int8", "fp8", "nvfp4", "mxfp4", "int4"}
    shipped: dict[tuple[str, str, str], list[str]] = {}

    for platform, architectures in profile["platforms"].items():
        for architecture, entry in architectures.items():
            for model_name, model_entry in entry.get("models", {}).items():
                modes = sorted(quantized.intersection(model_entry))
                if modes:
                    shipped[(platform, architecture, model_name)] = modes

    assert shipped == {
        ("nvidia", "sm_120", "Metric-Video-Depth-Anything-Large"): ["fp8"],
        ("nvidia", "sm_120", "depth-anything-large"): ["fp8"],
    }


def test_bundled_profile_exposes_both_retained_fp8_modes(monkeypatch):
    import stereo_runtime.precision_validation as validation_module

    monkeypatch.delenv("D2S_PRECISION_VALIDATION_FILE", raising=False)
    profile = json.loads(DEFAULT_PROFILE_PATH.read_text(encoding="utf-8"))
    models = profile["platforms"]["nvidia"]["sm_120"]["models"]

    for model_name, entry in models.items():
        monkeypatch.setattr(
            validation_module,
            "_runtime_fingerprint",
            lambda *_args, fingerprint=entry["fingerprint"]: fingerprint,
        )
        decision = precision_validation(
            _profile(),
            model_name=model_name,
            mode="fp8",
            backend="tensorrt_native",
            long_edge=518,
        )

        assert decision is not None
        assert decision.available is True
        assert decision.classification == "Recommended"


def test_unmeasured_model_returns_no_decision(monkeypatch, tmp_path):
    monkeypatch.setenv("D2S_PRECISION_VALIDATION_FILE", str(tmp_path / "missing.json"))

    assert (
        precision_validation(
            _profile(),
            model_name="model-a",
            mode="fp8",
            backend="tensorrt_native",
            long_edge=518,
        )
        is None
    )
