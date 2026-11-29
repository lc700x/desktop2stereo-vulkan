from __future__ import annotations

import torch
from stereo_runtime.depth_provider import DepthProfileResult
from stereo_runtime.providers.nvidia.tensorrt_native import (
    NativeTensorRtDepthProvider,
    _tensorrt_needs_fp16_residual_stabilization,
    _tensorrt_output_stats,
)


def test_tensorrt_output_stats_flags_nonfinite_values():
    stats = _tensorrt_output_stats(torch.tensor([[[1.0, float("nan"), float("inf")]]]))

    assert stats.finite is False
    assert stats.valid is False
    assert stats.nonfinite_count == 2
    assert "non-finite" in stats.reason


def test_tensorrt_output_stats_flags_all_zero_output():
    stats = _tensorrt_output_stats(torch.zeros(1, 1, 8, 8))

    assert stats.finite is True
    assert stats.valid is False
    assert stats.zero_count == 64
    assert "all-zero" in stats.reason


def test_tensorrt_output_stats_accepts_sparse_far_plane_zero():
    depth = torch.linspace(0.0, 1.0, 1000).reshape(1, 1, 25, 40)
    stats = _tensorrt_output_stats(depth)

    assert stats.finite is True
    assert stats.valid is True
    assert stats.reason is None


def test_tensorrt_stabilizes_fp16_residual_for_large_depthpro2_models():
    assert _tensorrt_needs_fp16_residual_stabilization("lc700x/DepthPro2", "DepthPro2-L") is True
    assert _tensorrt_needs_fp16_residual_stabilization("lc700x/DepthPro2", "DepthPro2-H") is True
    assert _tensorrt_needs_fp16_residual_stabilization("lc700x/DepthPro2", "DepthPro2-S") is False
    assert _tensorrt_needs_fp16_residual_stabilization("lc700x/DepthPro2", "DepthPro2-B") is False


def test_native_tensorrt_rejects_invalid_fp16_output(monkeypatch):
    provider = object.__new__(NativeTensorRtDepthProvider)
    provider.model_name = "DepthPro2-L"
    invalid = _tensorrt_output_stats(torch.zeros(1, 1, 2, 2))

    def predict_once(_rgb):
        provider._last_raw_output_stats = invalid
        return DepthProfileResult(
            depth=torch.zeros(1, 1, 2, 2),
            preprocess_ms=0.0,
            model_ms=1.0,
            postprocess_ms=0.0,
        )

    monkeypatch.setattr(provider, "_predict_profile_once", predict_once)

    try:
        NativeTensorRtDepthProvider.predict_profile(
            provider,
            torch.zeros(1, 3, 2, 2),
        )
    except RuntimeError as exc:
        assert "invalid depth output" in str(exc)
        assert "all-zero" in str(exc)
    else:
        raise AssertionError("invalid TensorRT output must not be returned")
