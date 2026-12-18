from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from stereo_runtime.providers.apple.coreml_quantization import (
    compare_depth_outputs,
    deterministic_coreml_inputs,
    quantization_profiles_for_mode,
    select_quantized_coreml_model,
    validate_depth_output,
)


def test_default_quantization_prefers_w8a8_with_weight_only_fallback() -> None:
    from stereo_runtime.providers.apple import coreml_quantization as module

    assert module._DEFAULT_QUANTIZATION_PROFILES == (
        "int8-w8a8",
        "int8-linear-per-channel",
    )


@pytest.mark.parametrize("mode", [None, "Auto", "auto", "", "default"])
def test_precision_mode_auto_keeps_environment_order(mode) -> None:
    assert quantization_profiles_for_mode(mode) is None


@pytest.mark.parametrize(
    "mode", ["FP32", "fp32", "Off", "off", "0", "false", "none", "disabled"]
)
def test_precision_mode_fp32_disables_quantization(mode) -> None:
    assert quantization_profiles_for_mode(mode) == ()


def test_precision_mode_w8a8_tries_both_w8a8_variants() -> None:
    assert quantization_profiles_for_mode("W8A8") == ("int8-w8a8", "int8-w8a8-full")
    assert quantization_profiles_for_mode("w8a8") == ("int8-w8a8", "int8-w8a8-full")


def test_precision_mode_int8_prefers_w8a8_with_weight_only_fallback() -> None:
    # W8A8 is tried first; weight-only INT8 is the fallback because the
    # coremltools W8A8 op-fusion pass currently fails to build for the
    # DepthPro2 family (fp16/fp32 dtype errors).
    assert quantization_profiles_for_mode("INT8") == (
        "int8-w8a8",
        "int8-w8a8-full",
        "int8-linear-per-channel",
    )
    assert quantization_profiles_for_mode("int8") == (
        "int8-w8a8",
        "int8-w8a8-full",
        "int8-linear-per-channel",
    )


def test_precision_mode_int8_weights_is_weight_only() -> None:
    assert quantization_profiles_for_mode("INT8 Weights") == (
        "int8-linear-per-channel",
    )
    assert quantization_profiles_for_mode("int8 weights") == (
        "int8-linear-per-channel",
    )


@pytest.mark.parametrize("mode", ["bogus", "int8-w8a8-full", "pal8-uniform-group32"])
def test_precision_mode_unknown_rejects_raw_profile_names(mode) -> None:
    with pytest.raises(ValueError):
        quantization_profiles_for_mode(mode)


def test_w8a8_build_failure_continues_to_weight_only_candidate(monkeypatch) -> None:
    from contextlib import contextmanager
    from types import SimpleNamespace

    pytest.importorskip("coremltools")
    from coremltools.optimize import coreml as optimize
    from stereo_runtime.providers.apple import coreml_quantization as module

    samples = deterministic_coreml_inputs("pixel_values", (1, 3, 8, 8))
    fallback = object()

    @contextmanager
    def fail_activation_graph(*_args, **_kwargs):
        raise RuntimeError("mixed precision failure")
        yield

    monkeypatch.setattr(
        module,
        "_activation_scale_dtype_compat",
        fail_activation_graph,
    )
    monkeypatch.setattr(
        optimize,
        "linear_quantize_weights",
        lambda *_args, **_kwargs: fallback,
    )

    candidates = list(
        module._candidate_models(
            SimpleNamespace(get_compiled_model_path=None),
            module._DEFAULT_QUANTIZATION_PROFILES,
            samples,
        )
    )

    assert candidates[0][0] == "int8-w8a8"
    assert isinstance(candidates[0][1], RuntimeError)
    assert candidates[1] == ("int8-linear-per-channel", fallback)


def test_depth_validation_rejects_nonfinite_zero_and_constant_outputs() -> None:
    good = np.arange(16, dtype=np.float32).reshape(1, 4, 4)
    nan = good.copy()
    nan[0, 0] = np.nan
    zero = np.zeros((1, 4, 4), dtype=np.float32)
    constant = np.ones((1, 4, 4), dtype=np.float32)

    assert validate_depth_output(good)[0] is True
    assert validate_depth_output(nan)[0] is False
    assert validate_depth_output(zero)[0] is False
    assert validate_depth_output(constant)[0] is False


def test_depth_comparison_is_scale_independent_and_finite() -> None:
    reference = np.linspace(1.0, 17.0, 64, dtype=np.float32).reshape(1, 8, 8)
    scaled = reference * 4.0
    shifted = reference + 0.5
    poisoned = reference.copy()
    poisoned[0, 0, 0] = np.inf

    same_scaled = compare_depth_outputs(reference, scaled)
    same_shifted = compare_depth_outputs(reference, shifted)
    invalid = compare_depth_outputs(reference, poisoned)

    assert same_scaled.normalized_rmse == 0.0
    assert same_shifted.normalized_rmse > 0.0
    assert math.isfinite(same_shifted.correlation)
    assert math.isinf(invalid.normalized_rmse)


def test_deterministic_inputs_are_bounded_and_reproducible() -> None:
    first = deterministic_coreml_inputs("pixel_values", (1, 3, 7, 9), count=3)
    second = deterministic_coreml_inputs("pixel_values", (1, 3, 7, 9), count=3)

    assert len(first) == 3
    for left, right in zip(first, second):
        value = left["pixel_values"]
        assert value.shape == (1, 3, 7, 9)
        assert np.isfinite(value).all()
        assert float(value.min()) >= -1.0
        assert float(value.max()) <= 1.0
        np.testing.assert_array_equal(value, right["pixel_values"])


def test_w8a8_candidate_quantizes_activations_before_weights(monkeypatch) -> None:
    pytest.importorskip("coremltools")
    from coremltools.optimize import coreml as optimize
    from stereo_runtime.providers.apple import coreml_quantization as module

    samples = deterministic_coreml_inputs("pixel_values", (1, 3, 8, 8))
    calls = []
    activation_model = object()
    weight_model = object()

    def quantize_activations(model, config, sample_data, **kwargs):
        calls.append(("activations", model, config, sample_data, kwargs))
        return activation_model

    def quantize_weights(model, config):
        calls.append(("weights", model, config))
        return weight_model

    monkeypatch.setattr(optimize, "linear_quantize_activations", quantize_activations)
    monkeypatch.setattr(optimize, "linear_quantize_weights", quantize_weights)

    candidates = list(
        module._candidate_models(
            object(),
                ("int8-w8a8",),
            samples,
        )
    )

    assert [call[0] for call in calls] == ["activations", "weights"]
    assert calls[0][3] == samples[:1]
    assert calls[1][1] is activation_model
    assert candidates == [("int8-w8a8", weight_model)]


def test_w8a8_temporal_stabilization_reduces_quantized_jitter() -> None:
    from stereo_runtime.providers.apple import coreml_quantization as module

    baseline = np.linspace(0.0, 1.0, 64, dtype=np.float32).reshape(1, 8, 8)
    jittered = baseline.copy()
    jittered[:, ::2] += 0.04

    stabilized = module._stabilize_outputs([baseline, jittered], 0.85)

    raw_delta = float(np.mean(np.abs(jittered - baseline)))
    stabilized_delta = float(np.mean(np.abs(stabilized[1] - stabilized[0])))
    assert stabilized_delta < raw_delta
    assert np.isfinite(stabilized[1]).all()


def test_selector_keeps_only_fastest_quality_passing_profile(monkeypatch, tmp_path) -> None:
    from stereo_runtime.providers.apple import coreml_quantization as module

    reference_path = tmp_path / "reference.mlpackage"
    reference_path.mkdir()

    class Candidate:
        def __init__(self, profile: str) -> None:
            self.profile = profile

        def save(self, path: str) -> None:
            package = module.Path(path)
            package.mkdir()
            (package / "weights.bin").write_bytes(self.profile.encode("ascii"))

    candidates = [
        ("int8-linear-per-channel", Candidate("int8-linear-per-channel")),
        ("pal8-uniform-group32", Candidate("pal8-uniform-group32")),
        ("pal6-uniform-group32", Candidate("pal6-uniform-group32")),
        ("pal4-uniform-group32", Candidate("pal4-uniform-group32")),
    ]
    samples = deterministic_coreml_inputs("pixel_values", (1, 3, 8, 8), count=3)
    reference_outputs = [
        np.linspace(0.1, 2.0, 64, dtype=np.float32).reshape(1, 8, 8)
        for _ in samples
    ]
    timings = {
        "reference": 50.0,
        "int8-linear-per-channel": 30.0,
        "pal8-uniform-group32": 10.0,
        "pal6-uniform-group32": 20.0,
        "pal4-uniform-group32": 15.0,
    }

    def outputs(profile: str):
        if profile == "pal8-uniform-group32":
            return [np.zeros_like(value) for value in reference_outputs]
        if profile == "pal4-uniform-group32":
            return [np.flip(value, axis=-1).copy() for value in reference_outputs]
        return [value.copy() for value in reference_outputs]

    monkeypatch.setattr(module, "_source_fingerprint", lambda _path: "source")
    monkeypatch.setattr(
        module,
        "_candidate_models",
        lambda _model, _profiles, _samples: iter(candidates),
    )
    monkeypatch.setattr(module, "_load_model", lambda path, _unit: str(path))

    def predict(model, _inputs, *, warmup=1):
        name = Path(model).name
        profile = (
            name.removeprefix("candidate-").removesuffix(".mlpackage")
            if name.startswith("candidate-")
            else "reference"
        )
        return outputs(profile), timings[profile]

    monkeypatch.setattr(module, "_predict_many", predict)

    selected = select_quantized_coreml_model(
        reference_path,
        inputs=samples,
        output_root=tmp_path / "quantized",
        target_fps=40.0,
        profiles=(
            "int8-linear-per-channel",
            "pal8-uniform-group32",
            "pal6-uniform-group32",
            "pal4-uniform-group32",
        ),
    )

    assert selected is not None
    assert selected.profile == "pal6-uniform-group32"
    assert selected.median_ms == 20.0
    assert selected.quality_pass is True
    assert selected.target_pass is True
    assert [path.name for path in (tmp_path / "quantized").glob("candidate-*.mlpackage")] == [
        "candidate-pal6-uniform-group32.mlpackage"
    ]


def test_rejected_candidate_is_removed_and_failure_is_cached(monkeypatch, tmp_path) -> None:
    from stereo_runtime.providers.apple import coreml_quantization as module

    reference_path = tmp_path / "reference.mlpackage"
    reference_path.mkdir()
    samples = deterministic_coreml_inputs("pixel_values", (1, 3, 8, 8))
    reference = np.linspace(0.1, 2.0, 64, dtype=np.float32).reshape(1, 8, 8)
    predictions = []

    class Candidate:
        def save(self, path: str) -> None:
            package = Path(path)
            package.mkdir()
            (package / "weights.bin").write_bytes(b"candidate")

    monkeypatch.setattr(module, "_source_fingerprint", lambda _path: "source")
    monkeypatch.setattr(
        module,
        "_candidate_models",
        lambda _model, _profiles, _samples: iter(
            [("int8-linear-per-channel", Candidate())]
        ),
    )
    monkeypatch.setattr(module, "_load_model", lambda path, _unit: str(path))

    def predict(model, _inputs, *, warmup=1):
        predictions.append(str(model))
        if str(model).endswith("reference.mlpackage"):
            return [reference.copy() for _ in samples], 50.0
        return [np.zeros_like(reference) for _ in samples], 20.0

    monkeypatch.setattr(module, "_predict_many", predict)

    output_root = tmp_path / "quantized"
    first = select_quantized_coreml_model(
        reference_path,
        inputs=samples,
        output_root=output_root,
        profiles=("int8-linear-per-channel",),
    )
    first_prediction_count = len(predictions)
    second = select_quantized_coreml_model(
        reference_path,
        inputs=samples,
        output_root=output_root,
        profiles=("int8-linear-per-channel",),
    )

    assert first is None
    assert second is None
    assert len(predictions) == first_prediction_count == 2
    assert list(output_root.glob("candidate-*.mlpackage")) == []
