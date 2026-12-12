from __future__ import annotations

import json

from stereo_runtime.gpu_capabilities import GpuComputeProfile
from stereo_runtime.precision_validation import precision_validation


def _profile() -> GpuComputeProfile:
    return GpuComputeProfile(
        vendor="nvidia",
        architecture="blackwell",
        arch_token="sm_120",
        device_name="Test GPU",
        device_index=0,
        runtime="cuda",
        hardware_precisions=("fp32", "fp16", "int8", "fp8", "nvfp4", "mxfp4", "int4"),
    )


def test_measured_slower_quantization_is_rejected(tmp_path, monkeypatch):
    profile_path = tmp_path / "precision.json"
    profile_path.write_text(
        json.dumps(
            {
                "platforms": {
                    "nvidia": {
                        "sm_120": {
                            "models": {
                                "model-a": {
                                    "fp16": {"status": "ok", "fps": 100.0},
                                    "int8": {
                                        "status": "ok",
                                        "quality_pass": True,
                                        "finite": True,
                                        "zero_free": True,
                                        "fps": 80.0,
                                    },
                                }
                            }
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("D2S_PRECISION_VALIDATION_FILE", str(profile_path))

    decision = precision_validation(_profile(), model_name="model-a", mode="int8")

    assert decision is not None
    assert decision.available is False
    assert "not faster than FP16" in decision.reason


def test_measured_faster_quantization_is_accepted(tmp_path, monkeypatch):
    profile_path = tmp_path / "precision.json"
    profile_path.write_text(
        json.dumps(
            {
                "platforms": {
                    "nvidia": {
                        "sm_120": {
                            "models": {
                                "model-a": {
                                    "fp16": {"status": "ok", "fps": 100.0},
                                    "int4": {
                                        "status": "ok",
                                        "quality_pass": True,
                                        "finite": True,
                                        "zero_free": True,
                                        "fps": 170.0,
                                    },
                                }
                            }
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("D2S_PRECISION_VALIDATION_FILE", str(profile_path))

    decision = precision_validation(_profile(), model_name="model-a", mode="int4")

    assert decision is not None
    assert decision.available is True


def test_unmeasured_model_keeps_runtime_probe_path(monkeypatch, tmp_path):
    monkeypatch.setenv("D2S_PRECISION_VALIDATION_FILE", str(tmp_path / "missing.json"))

    assert precision_validation(_profile(), model_name="model-a", mode="fp8") is None
