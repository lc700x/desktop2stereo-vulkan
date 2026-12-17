"""CoreML settings plumbing tests through the runtime adapter (ported)."""

from dataclasses import replace

import pytest
import torch

from stereo_runtime.adapter import (
    StereoRuntimeConfig,
    depth_provider_config_from_runtime,
    runtime_config_from_d2s_settings,
)


def test_settings_map_coreml_flags() -> None:
    config = runtime_config_from_d2s_settings(
        {"CoreML": "true", "Recompile CoreML": "1", "Depth Model": "xingyang1/Distill-Any-Depth-Small-hf"},
        cache_dir="/tmp/d2s-models",
        device="mps",
    )
    assert config.use_coreml is True
    assert config.recompile_coreml is True


@pytest.mark.parametrize(
    ("setting", "expected"),
    [
        ("Auto", "auto"),
        ("FP32", "fp32"),
        ("INT8", "int8"),
        ("INT8 Weights", "int8-weights"),
        ("W8A8", "w8a8"),
        ("Off", "off"),
    ],
)
def test_settings_map_coreml_precision_modes(setting: str, expected: str) -> None:
    config = runtime_config_from_d2s_settings(
        {
            "CoreML": True,
            "Core ML Precision": setting,
            "Depth Model": "xingyang1/Distill-Any-Depth-Small-hf",
        },
        cache_dir="/tmp/d2s-models",
        device="mps",
    )
    assert config.coreml_quantization == expected


def test_settings_fall_back_to_legacy_quantization_key() -> None:
    config = runtime_config_from_d2s_settings(
        {
            "CoreML": True,
            "Core ML Quantization": "Int8 Weights",
            "Depth Model": "xingyang1/Distill-Any-Depth-Small-hf",
        },
        cache_dir="/tmp/d2s-models",
        device="mps",
    )
    assert config.coreml_quantization == "int8-weights"


def test_settings_default_coreml_precision_is_auto() -> None:
    config = runtime_config_from_d2s_settings(
        {"CoreML": True, "Depth Model": "xingyang1/Distill-Any-Depth-Small-hf"},
        cache_dir="/tmp/d2s-models",
        device="mps",
    )
    assert config.coreml_quantization == "auto"


def test_settings_default_coreml_flags_off() -> None:
    config = runtime_config_from_d2s_settings(
        {"Depth Model": "xingyang1/Distill-Any-Depth-Small-hf"},
        cache_dir="/tmp/d2s-models",
        device="mps",
    )
    assert config.use_coreml is False
    assert config.recompile_coreml is False


def test_legacy_mlx_setting_does_not_disable_coreml_or_select_removed_backend() -> None:
    config = runtime_config_from_d2s_settings(
        {
            "Depth Model": "xingyang1/Distill-Any-Depth-Small-hf",
            "CoreML": True,
            "MLX": True,
        },
        cache_dir="/tmp/d2s-models",
        device="mps",
    )

    assert config.depth_backend == "auto"
    assert config.use_coreml is True


@pytest.mark.parametrize("backend", ["mlx", "apple_mlx", "mlx_metal"])
def test_legacy_mlx_backend_selection_falls_back_to_auto(backend: str) -> None:
    config = runtime_config_from_d2s_settings(
        {
            "Depth Model": "xingyang1/Distill-Any-Depth-Small-hf",
            "Depth Backend": backend,
        },
        cache_dir="/tmp/d2s-models",
        device="mps",
    )

    assert config.depth_backend == "auto"


@pytest.mark.parametrize("backend", ["pytorch_mps", "mps", "apple_mps", "coreml"])
def test_legacy_apple_backend_selection_falls_back_to_auto(backend: str) -> None:
    config = runtime_config_from_d2s_settings(
        {
            "Depth Model": "xingyang1/Distill-Any-Depth-Small-hf",
            "Depth Backend": backend,
            "CoreML": True,
        },
        cache_dir="/tmp/d2s-models",
        device="mps",
    )

    assert config.depth_backend == "auto"
    assert config.use_coreml is True


def test_depth_aa_defaults_to_two_and_preserves_explicit_zero() -> None:
    default_config = runtime_config_from_d2s_settings(
        {"Depth Model": "xingyang1/Distill-Any-Depth-Small-hf"},
        cache_dir="/tmp/d2s-models",
        device="cuda",
    )
    explicit_config = runtime_config_from_d2s_settings(
        {
            "Depth Model": "xingyang1/Distill-Any-Depth-Small-hf",
            "Anti-aliasing": 0,
            "Depth Antialias Strength": 0.0,
        },
        cache_dir="/tmp/d2s-models",
        device="cuda",
    )

    assert default_config.depth_antialias_strength == 2.0
    assert explicit_config.depth_antialias_strength == 0.0


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA is required for the CUDA graph flag mapping",
)
def test_settings_map_cuda_graph_flag() -> None:
    config = runtime_config_from_d2s_settings(
        {"Depth Model": "xingyang1/Distill-Any-Depth-Small-hf", "Depth CUDA Graph": "true"},
        cache_dir="/tmp/d2s-models",
        device="cuda",
    )
    assert config.use_cuda_graph is True


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA is required for the CUDA graph flag mapping",
)
@pytest.mark.parametrize("run_mode", ["Moonlight Streamer", "Local Viewer", "3D Monitor"])
def test_presentation_tensorrt_enables_cuda_graph_unless_explicitly_disabled(run_mode) -> None:
    settings = {
        "Depth Model": "xingyang1/Distill-Any-Depth-Small-hf",
        "Run Mode": run_mode,
        "TensorRT": True,
    }
    default_config = runtime_config_from_d2s_settings(
        settings,
        cache_dir="/tmp/d2s-models",
        device="cuda",
    )
    disabled_config = runtime_config_from_d2s_settings(
        {**settings, "Depth CUDA Graph": False},
        cache_dir="/tmp/d2s-models",
        device="cuda",
    )

    assert default_config.use_cuda_graph is True
    assert disabled_config.use_cuda_graph is False
    assert default_config.depth_strength == disabled_config.depth_strength == 0.48
    assert default_config.convergence == disabled_config.convergence == 0.5
    assert default_config.output_format == disabled_config.output_format == "half_sbs"
    assert depth_provider_config_from_runtime(default_config).execution_slot_count == 2


def test_runtime_config_forwards_to_depth_provider_config() -> None:
    config = StereoRuntimeConfig(
        model_id="xingyang1/Distill-Any-Depth-Small-hf",
        cache_dir="/tmp/d2s-models",
        device="mps",
        use_coreml=True,
        recompile_coreml=False,
    )
    dpc = depth_provider_config_from_runtime(config)
    assert dpc.use_coreml is True
    assert dpc.recompile_coreml is False
    assert dpc.coreml_quantization == "auto"


def test_runtime_config_forwards_quantization_mode_to_depth_provider_config() -> None:
    config = StereoRuntimeConfig(
        model_id="xingyang1/Distill-Any-Depth-Small-hf",
        cache_dir="/tmp/d2s-models",
        device="mps",
        use_coreml=True,
        coreml_quantization="w8a8",
    )
    dpc = depth_provider_config_from_runtime(config)
    assert dpc.coreml_quantization == "w8a8"


def test_cuda_graph_uses_two_inference_slots_without_changing_depth_config() -> None:
    config = StereoRuntimeConfig(
        model_id="xingyang1/Distill-Any-Depth-Small-hf",
        cache_dir="/tmp/d2s-models",
        device="cuda",
        depth_backend="tensorrt_native",
        use_cuda_graph=True,
        parallel_inference=False,
        parallel_inference_workers=1,
    )

    depth_config = depth_provider_config_from_runtime(config)

    assert depth_config.execution_slot_count == 2
    assert depth_config.depth_upsample == config.depth_upsample


@pytest.mark.parametrize(
    "run_mode", ["OpenXR Link", "MJPEG Streamer", "RTMP Streamer", ""]
)
def test_cuda_graph_default_does_not_change_other_outputs(monkeypatch, run_mode) -> None:
    monkeypatch.delenv("D2S_OPENXR_CUDA_GRAPH", raising=False)
    monkeypatch.setattr(torch.version, "hip", None)
    config = runtime_config_from_d2s_settings({
        "Depth Model": "Distill-Any-Depth-Small",
        "Run Mode": run_mode,
        "TensorRT": True,
    })
    assert config.use_cuda_graph is False


@pytest.mark.parametrize(
    "run_mode", ["Local Viewer", "3D Monitor", "Moonlight Streamer"]
)
def test_presenters_get_two_inference_slots_by_default(monkeypatch, run_mode) -> None:
    """Local presentation keeps the CUDA graph and its two execution slots."""
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.delenv("D2S_OPENXR_CUDA_GRAPH", raising=False)
    config = runtime_config_from_d2s_settings(
        {
            "Depth Model": "Distill-Any-Depth-Small",
            "Run Mode": run_mode,
            "TensorRT": True,
        },
        cache_dir="/tmp/d2s-models",
        device="cuda",
    )
    assert config.use_cuda_graph is True
    assert depth_provider_config_from_runtime(config).execution_slot_count == 2
    assert config.depth_strength == 0.48
    assert config.convergence == 0.5


def test_openxr_cuda_graph_is_opt_in_but_native_tensorrt_uses_two_slots(monkeypatch) -> None:
    monkeypatch.setattr(torch.version, "hip", None)
    settings = {
        "Depth Model": "Distill-Any-Depth-Small",
        "Run Mode": "OpenXR Link",
        "TensorRT": True,
    }

    monkeypatch.delenv("D2S_OPENXR_CUDA_GRAPH", raising=False)
    default = runtime_config_from_d2s_settings(settings, cache_dir="/tmp/d2s-models", device="cuda")
    assert default.use_cuda_graph is False
    assert depth_provider_config_from_runtime(default).execution_slot_count == 2
    assert depth_provider_config_from_runtime(replace(default, parallel_inference_workers=3)).execution_slot_count == 3
    assert depth_provider_config_from_runtime(replace(default, depth_backend="onnx_cuda")).execution_slot_count == 1

    monkeypatch.setenv("D2S_OPENXR_CUDA_GRAPH", "1")
    enabled = runtime_config_from_d2s_settings(settings, cache_dir="/tmp/d2s-models", device="cuda")
    assert enabled.use_cuda_graph is True
    assert depth_provider_config_from_runtime(enabled).execution_slot_count == 2
    # Scheduling only: no depth or stereo visual parameters change.
    assert enabled.depth_strength == default.depth_strength == 0.48
    assert enabled.convergence == default.convergence == 0.5


@pytest.mark.parametrize("on", ["1", "true", "yes", "on"])
def test_openxr_cuda_graph_opt_in_aliases(monkeypatch, on) -> None:
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setenv("D2S_OPENXR_CUDA_GRAPH", on)
    config = runtime_config_from_d2s_settings(
        {
            "Depth Model": "Distill-Any-Depth-Small",
            "Run Mode": "OpenXR Link",
            "TensorRT": True,
        },
        cache_dir="/tmp/d2s-models",
        device="cuda",
    )
    assert config.use_cuda_graph is True


def test_explicit_cuda_graph_setting_still_wins_for_openxr(monkeypatch) -> None:
    monkeypatch.setenv("D2S_OPENXR_CUDA_GRAPH", "1")
    config = runtime_config_from_d2s_settings(
        {
            "Depth Model": "Distill-Any-Depth-Small",
            "Run Mode": "OpenXR Link",
            "TensorRT": True,
            "Depth CUDA Graph": False,
        },
        cache_dir="/tmp/d2s-models",
        device="cuda",
    )
    assert config.use_cuda_graph is False


@pytest.mark.parametrize("override", [{"CUDA Graph": "false"}, {"Parallel Inference Workers": 2}, {"TensorRT": False}])
def test_local_cuda_graph_default_respects_backend_workers_and_legacy_opt_out(monkeypatch, override) -> None:
    monkeypatch.setattr(torch.version, "hip", None)
    config = runtime_config_from_d2s_settings({
        "Depth Model": "Distill-Any-Depth-Small",
        "Run Mode": "Local Viewer",
        "TensorRT": True,
        **override,
    })
    assert config.use_cuda_graph is False
