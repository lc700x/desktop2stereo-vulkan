import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import stereo_runtime.providers.amd.migraphx as migraphx_provider
import torch
from stereo_runtime.depth_provider import (
    MIN_DEPTH_RESPONSE,
    DepthProviderConfig,
    _postprocess_model_depth,
    create_depth_provider,
)
from stereo_runtime.providers.amd import (
    GenericTorchRocmDepthProvider,
    MIGraphXDepthProvider,
    TorchRocmDepthProvider,
)


@pytest.mark.parametrize("profile_sync", [False, True])
def test_migraphx_factory_preserves_profile_sync(monkeypatch, profile_sync):
    provider = SimpleNamespace()
    monkeypatch.setattr(
        "stereo_runtime.providers.amd.create_migraphx_rocm_provider", lambda **kwargs: provider
    )
    result = create_depth_provider(DepthProviderConfig(backend="migraphx_rocm", profile_sync=profile_sync))
    assert result is provider
    assert result.profile_sync is profile_sync


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_migraphx_profile_does_not_synchronize_normal_inference(monkeypatch, tmp_path, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("GPU timing requires a CUDA/ROCm device")
    monkeypatch.setenv("D2S_CUDA_STAGE_EVENTS", "1")
    provider = MIGraphXDepthProvider(device=device, onnx_path=tmp_path / "model_fp16_2x3.onnx")
    predicted = torch.arange(6, dtype=torch.float32, device=device).reshape(1, 2, 3)

    class Engine:
        input_image_size = (2, 3)

        def __call__(self, tensor):
            return predicted

    monkeypatch.setattr(provider, "load", lambda: Engine())
    # An already-submitted model output is enough to exercise preprocessing,
    # postprocessing and stream timing without model downloads or MIGraphX.
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: pytest.fail("device-wide synchronization"))
    result = provider.predict_profile(torch.zeros(1, 3, 8, 12, device=device))
    assert result.depth.shape == (1, 1, 8, 12)
    if device == "cuda":
        torch.cuda.current_stream().synchronize()
        events = result.cuda_timing_events
        assert {"depth_pre_start", "depth_pre_end", "depth_model_start", "depth_model_end",
                "depth_post_start", "depth_post_end"} <= events.keys()
        assert events["depth_pre_start"].elapsed_time(events["depth_post_end"]) >= 0
    else:
        assert result.cuda_timing_events == {}
    assert torch.isfinite(result.depth).all()
    assert float(result.depth.min().item()) == pytest.approx(MIN_DEPTH_RESPONSE, rel=1e-5)
    assert float(result.depth.max().item()) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="explicit profiling requires CUDA/ROCm")
def test_migraphx_explicit_profile_sync_still_waits(monkeypatch, tmp_path):
    provider = MIGraphXDepthProvider(device="cuda", onnx_path=tmp_path / "model_fp16_2x3.onnx")
    provider.profile_sync = True
    predicted = torch.arange(6, dtype=torch.float32, device="cuda").reshape(1, 2, 3)

    class Engine:
        input_image_size = (2, 3)

        def __call__(self, tensor):
            return predicted

    monkeypatch.setattr(provider, "load", lambda: Engine())
    synchronize = torch.cuda.synchronize
    calls = []

    def sync(device):
        calls.append(device)
        synchronize(device)

    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    result = provider.predict_profile(torch.zeros(1, 3, 8, 12, device="cuda"))
    assert calls == [provider.device] * 5
    assert result.depth.shape == (1, 1, 8, 12)


def test_depthpro2_migraphx_rejects_all_zero_depth(monkeypatch, tmp_path):
    provider = MIGraphXDepthProvider(
        device="cpu",
        onnx_path=tmp_path / "depthpro2_fp16_288x512.onnx",
        model_id="lc700x/DepthPro2",
        model_name="DepthPro2-S",
        depth_resolution=512,
        allow_pytorch_fallback=False,
    )
    predicted = torch.zeros(1, 1, 2, 3)

    class Engine:
        input_image_size = (2, 3)

        def __call__(self, tensor):
            return predicted

    monkeypatch.setattr(provider, "load", lambda: Engine())
    with pytest.raises(RuntimeError, match="constant finite output"):
        provider.predict_profile(torch.zeros(1, 3, 8, 12))


def test_create_pytorch_rocm_provider_marks_backend():
    provider = create_depth_provider(
        DepthProviderConfig(
            backend="pytorch_rocm",
            device="cuda",
            local_files_only=True,
            prefer_tensorrt=True,
            prefer_onnx=True,
        )
    )

    assert isinstance(provider, TorchRocmDepthProvider)
    assert provider.info.depth_backend == "pytorch_rocm"
    assert provider.info.runtime == "transformers-rocm"
    assert provider.info.execution_provider == "ROCm PyTorch"
    assert provider.info.output_device == "cuda"


def test_create_pytorch_rocm_provider_supports_generic_models():
    provider = create_depth_provider(
        DepthProviderConfig(
            backend="amd_rocm",
            model_id="apple/DepthPro-hf",
            model_name="DepthPro-Large",
            device="cuda",
            local_files_only=True,
            depth_resolution=518,
            patch_size=14,
        )
    )

    assert isinstance(provider, GenericTorchRocmDepthProvider)
    assert provider.info.model_id == "apple/DepthPro-hf"
    assert provider.info.model_name == "DepthPro-Large"
    assert provider.info.depth_backend == "pytorch_rocm"


def test_create_migraphx_rocm_provider_falls_back_to_pytorch_rocm(monkeypatch):
    monkeypatch.setattr(migraphx_provider, "is_rocm_torch_available", lambda: True)
    monkeypatch.setattr(migraphx_provider, "is_migraphx_available", lambda: False)

    provider = create_depth_provider(
        DepthProviderConfig(
            backend="migraphx_rocm",
            device="cuda",
            local_files_only=True,
            allow_pytorch_fallback=True,
            prefer_tensorrt=False,
            prefer_onnx=False,
        )
    )

    assert isinstance(provider, TorchRocmDepthProvider)
    assert provider.info.depth_backend == "pytorch_rocm"
    assert provider.info.fallback_reason == "migraphx is not installed"


def test_depthpro2_keeps_migraphx_when_explicitly_requested(monkeypatch, tmp_path):
    monkeypatch.setattr(migraphx_provider, "is_rocm_torch_available", lambda: True)
    monkeypatch.setattr(migraphx_provider, "is_migraphx_available", lambda: True)
    onnx_path = tmp_path / "depthpro2.onnx"
    graph_path = tmp_path / "depthpro2.mgx"
    onnx_path.write_bytes(b"onnx")
    graph_path.write_bytes(b"mgx")

    provider = migraphx_provider.create_migraphx_rocm_provider(
        model_id="lc700x/DepthPro2",
        model_name="DepthPro2-S",
        device="cpu",
        cache_dir=tmp_path,
        onnx_path=onnx_path,
        graph_path=graph_path,
        depth_resolution=512,
        allow_pytorch_fallback=True,
    )

    assert isinstance(provider, MIGraphXDepthProvider)
    assert provider.model_family == "depth-pro-2"


def test_create_migraphx_rocm_provider_preserves_model_id_and_size(monkeypatch, tmp_path):
    monkeypatch.setattr(migraphx_provider, "is_rocm_torch_available", lambda: True)
    monkeypatch.setattr(migraphx_provider, "is_migraphx_available", lambda: True)

    provider = create_depth_provider(
        DepthProviderConfig(
            backend="migraphx_rocm",
            model_id="apple/DepthPro-hf",
            model_name="DepthPro-Large",
            device="cpu",
            cache_dir=tmp_path,
            onnx_path=tmp_path / "model_fp16_1536x1536.onnx",
            engine_path=tmp_path / "model_fp16_1536x1536.mgx",
            depth_resolution=1536,
            patch_size=14,
            allow_pytorch_fallback=False,
        )
    )

    assert isinstance(provider, MIGraphXDepthProvider)
    assert provider.info.model_id == "apple/DepthPro-hf"
    assert provider.info.model_name == "DepthPro-Large"
    assert provider.info.depth_resolution == 1536
    assert provider.preprocessor.input_size(2160, 3840) == (1536, 1536)


def test_create_migraphx_rocm_provider_resolves_missing_onnx_before_rebuild(monkeypatch, tmp_path):
    monkeypatch.setattr(migraphx_provider, "is_rocm_torch_available", lambda: True)
    monkeypatch.setattr(migraphx_provider, "is_migraphx_available", lambda: True)
    generated_onnx = tmp_path / "generated.onnx"
    generated_onnx.write_bytes(b"onnx")
    generated_graph = tmp_path / "generated.mgx"
    calls = {}

    def prepare_model_artifacts(model_id, **kwargs):
        calls["model_id"] = model_id
        calls["kwargs"] = kwargs
        return SimpleNamespace(
            selected_onnx_path=generated_onnx,
            selected_migraphx_path=None,
            paths=SimpleNamespace(migraphx_fp16_path=generated_graph),
        )

    import stereo_runtime.model_artifacts as model_artifacts

    monkeypatch.setattr(model_artifacts, "prepare_model_artifacts", prepare_model_artifacts)
    missing_onnx = tmp_path / "model_fp16_196x336.onnx"
    graph_path = tmp_path / "model_fp16_196x336.mgx"

    provider = migraphx_provider.create_migraphx_rocm_provider(
        model_id="depth-anything/Video-Depth-Anything-Small",
        model_name="Video-Depth-Anything-Small",
        device="cpu",
        cache_dir=tmp_path,
        onnx_path=missing_onnx,
        graph_path=graph_path,
        build_graph=True,
        depth_resolution=336,
        patch_size=14,
        allow_pytorch_fallback=False,
    )

    assert calls["model_id"] == "depth-anything/Video-Depth-Anything-Small"
    assert calls["kwargs"]["export_width"] == 336
    assert provider.onnx_path == generated_onnx
    assert provider.graph_path == graph_path


def test_build_migraphx_graph_uses_fp8_then_saves(monkeypatch, tmp_path, capsys):
    calls = []

    class Program:
        def compile(self, target, offload_copy=False):
            calls.append(("compile", target, offload_copy))

    fake_mx = types.SimpleNamespace(
        parse_onnx=lambda path: calls.append(("parse", path)) or Program(),
        get_target=lambda name: calls.append(("target", name)) or name,
        autocast_fp8=lambda prog: calls.append("fp8"),
        quantize_fp16=lambda prog: calls.append("fp16"),
        save=lambda prog, path: calls.append(("save", path)),
    )
    monkeypatch.setitem(sys.modules, "migraphx", fake_mx)
    onnx_path = tmp_path / "model.onnx"
    graph_path = tmp_path / "model.mgx"
    onnx_path.write_bytes(b"onnx")

    assert migraphx_provider.build_migraphx_graph(onnx_path, graph_path) == graph_path
    assert "fp8" in calls
    assert "fp16" not in calls
    assert ("compile", "gpu", False) in calls

    events = [
        json.loads(line.removeprefix("[D2S_PROGRESS] "))
        for line in capsys.readouterr().out.splitlines() if line.startswith("[D2S_PROGRESS] ")
    ]
    assert list(dict.fromkeys(event["desc"] for event in events if event["state"] == "running")) == [
        "Parsing ONNX for MIGraphX: model.onnx",
        "Optimizing MIGraphX graph: model.mgx",
        "Building MIGraphX graph: model.mgx",
        "Saving MIGraphX graph: model.mgx",
    ]
    assert events[-1]["state"] == "complete"
    assert events[-1]["percent"] == 100.0


@pytest.mark.parametrize("precision", ["int8", "fp8", "int4", "mxfp4"])
def test_quantized_migraphx_uses_program_level_fp8_then_fp16_fallback(monkeypatch, tmp_path, precision):
    calls = []

    class Program:
        def compile(self, target, offload_copy=False):
            calls.append(("compile", target, offload_copy))

        def get_parameter_shapes(self):
            return {"input": object()}

    fake_mx = types.SimpleNamespace(
        parse_onnx=lambda path: calls.append(("parse", path)) or Program(),
        get_target=lambda name: name,
        argument=lambda value: value,
        quantize_fp8=lambda prog, target, calibration=None: calls.append(("quantize_fp8", len(calibration))),
        autocast_fp8=lambda prog: calls.append(("autocast_fp8",)),
        quantize_fp16=lambda prog: calls.append(("quantize_fp16",)),
        save=lambda prog, path: None,
    )
    monkeypatch.setitem(sys.modules, "migraphx", fake_mx)

    if precision == "int8":
        def fake_int8(source, target, *, calibration_data):
            calls.append(("quantize_int8", len(calibration_data)))
            Path(target).write_bytes(b"onnx")

        monkeypatch.setattr(
            "stereo_runtime.migraphx_quantization.quantize_onnx_int8_for_migraphx",
            fake_int8,
        )
    elif precision in {"int4", "mxfp4"}:
        def fake_lowbit(mode, source, target):
            calls.append(("prepare_lowbit", mode))
            target.write_bytes(b"onnx")

        monkeypatch.setattr(
            "stereo_runtime.migraphx_lowbit_quantization.prepare_lowbit_onnx",
            fake_lowbit,
        )

    onnx_path = tmp_path / "model.onnx"
    graph_path = tmp_path / "model.mgx"
    onnx_path.write_bytes(b"onnx")
    calibration_data = [torch.zeros(1, 3, 8, 8)] if precision in {"int8", "fp8"} else None

    migraphx_provider.build_migraphx_graph(
        onnx_path,
        graph_path,
        precision=precision,
        calibration_data=calibration_data,
        force=True,
    )

    assert ("autocast_fp8",) in calls
    assert ("quantize_fp16",) not in calls
    assert not any(call[0] == "lower_fp16" for call in calls if isinstance(call, tuple))
    assert ("compile", "gpu", False) in calls


def test_quantized_migraphx_retries_fp16_when_fp8_fallback_compile_fails(monkeypatch, tmp_path):
    calls = []

    class Program:
        def __init__(self):
            self.fp8 = False

        def compile(self, target, offload_copy=False):
            calls.append(("compile", self.fp8, target, offload_copy))
            if self.fp8:
                raise RuntimeError("FP8 target unsupported")

        def get_parameter_shapes(self):
            return {"input": object()}

    def parse_onnx(path):
        calls.append(("parse", Path(path).name))
        return Program()

    def autocast_fp8(program):
        calls.append(("autocast_fp8",))
        program.fp8 = True

    fake_mx = types.SimpleNamespace(
        parse_onnx=parse_onnx,
        get_target=lambda name: name,
        autocast_fp8=autocast_fp8,
        quantize_fp16=lambda program: calls.append(("quantize_fp16",)),
        save=lambda program, path: calls.append(("save", program.fp8)),
    )
    monkeypatch.setitem(sys.modules, "migraphx", fake_mx)

    def fake_lowbit(mode, source, target):
        Path(target).write_bytes(b"onnx")

    monkeypatch.setattr(
        "stereo_runtime.migraphx_lowbit_quantization.prepare_lowbit_onnx",
        fake_lowbit,
    )

    onnx_path = tmp_path / "model.onnx"
    graph_path = tmp_path / "model.mgx"
    onnx_path.write_bytes(b"onnx")

    migraphx_provider.build_migraphx_graph(
        onnx_path,
        graph_path,
        precision="int4",
        force=True,
    )

    assert ("compile", True, "gpu", False) in calls
    assert ("compile", False, "gpu", False) in calls
    assert ("quantize_fp16",) in calls
    assert ("save", False) in calls


def test_build_migraphx_graph_explicit_fp16_stays_fp16(monkeypatch, tmp_path):
    calls = []

    class Program:
        def compile(self, target, offload_copy=False):
            calls.append(("compile", target, offload_copy))

    fake_mx = types.SimpleNamespace(
        parse_onnx=lambda path: Program(),
        get_target=lambda name: name,
        autocast_fp8=lambda prog: calls.append("fp8"),
        quantize_fp16=lambda prog: calls.append("fp16"),
        save=lambda prog, path: None,
    )
    monkeypatch.setitem(sys.modules, "migraphx", fake_mx)
    onnx_path = tmp_path / "model.onnx"
    graph_path = tmp_path / "model.mgx"
    onnx_path.write_bytes(b"onnx")

    migraphx_provider.build_migraphx_graph(onnx_path, graph_path, precision="fp16")

    assert "fp8" not in calls
    assert "fp16" in calls


def test_build_migraphx_graph_falls_back_to_fp16(monkeypatch, tmp_path):
    calls = []

    class Program:
        def compile(self, target, offload_copy=False):
            calls.append(("compile", target, offload_copy))

    def fail_fp8(_prog):
        calls.append("fp8")
        raise RuntimeError("fp8 unsupported")

    fake_mx = types.SimpleNamespace(
        parse_onnx=lambda path: Program(),
        get_target=lambda name: name,
        autocast_fp8=fail_fp8,
        quantize_fp16=lambda prog: calls.append("fp16"),
        save=lambda prog, path: None,
    )
    monkeypatch.setitem(sys.modules, "migraphx", fake_mx)
    onnx_path = tmp_path / "model.onnx"
    graph_path = tmp_path / "model.mgx"
    onnx_path.write_bytes(b"onnx")

    migraphx_provider.build_migraphx_graph(onnx_path, graph_path)

    assert calls[:2] == ["fp8", "fp16"]


def test_build_migraphx_graph_force_fp32_skips_quantization(monkeypatch, tmp_path):
    calls = []

    class Program:
        def compile(self, target, offload_copy=False):
            calls.append(("compile", target, offload_copy))

    fake_mx = types.SimpleNamespace(
        parse_onnx=lambda path: Program(),
        get_target=lambda name: name,
        autocast_fp8=lambda prog: calls.append("fp8"),
        quantize_fp16=lambda prog: calls.append("fp16"),
        save=lambda prog, path: None,
    )
    monkeypatch.setitem(sys.modules, "migraphx", fake_mx)
    onnx_path = tmp_path / "model.onnx"
    graph_path = tmp_path / "model.mgx"
    onnx_path.write_bytes(b"onnx")

    migraphx_provider.build_migraphx_graph(onnx_path, graph_path, force_fp32=True)

    assert "fp8" not in calls
    assert "fp16" not in calls
    assert ("compile", "gpu", False) in calls


def test_build_migraphx_graph_cached_graph_skips_build_progress(monkeypatch, tmp_path, capsys):
    monkeypatch.setitem(sys.modules, "migraphx", None)
    graph_path = tmp_path / "model.mgx"
    graph_path.write_bytes(b"cached")

    assert migraphx_provider.build_migraphx_graph(tmp_path / "missing.onnx", graph_path) == graph_path
    assert "[D2S_PROGRESS]" not in capsys.readouterr().out
    assert graph_path.read_bytes() == b"cached"


def test_build_migraphx_graph_compile_failure_stops_progress_and_skips_save(monkeypatch, tmp_path, capsys):
    class Program:
        def compile(self, target, offload_copy=False):
            raise RuntimeError("compile failed")

    fake_mx = SimpleNamespace(
        parse_onnx=lambda path: Program(), get_target=lambda name: name,
        save=lambda *args: pytest.fail("failed graph must not be saved"),
    )
    monkeypatch.setitem(sys.modules, "migraphx", fake_mx)
    onnx_path = tmp_path / "model.onnx"
    onnx_path.write_bytes(b"onnx")

    with pytest.raises(RuntimeError, match="compile failed"):
        migraphx_provider.build_migraphx_graph(onnx_path, tmp_path / "model.mgx", force_fp32=True)

    events = [
        json.loads(line.removeprefix("[D2S_PROGRESS] "))
        for line in capsys.readouterr().out.splitlines() if line.startswith("[D2S_PROGRESS] ")
    ]
    assert events[-1]["desc"] == "Building MIGraphX graph: model.mgx"
    assert events[-1]["state"] == "failed"
    assert events[-1]["percent"] is None


def test_fast_depth_postprocess_sanitizes_without_host_validation():
    raw = torch.tensor(
        [[[[float("nan"), float("inf"), float("-inf"), 0.0]]]],
        dtype=torch.float32,
    )
    depth = _postprocess_model_depth(
        raw, "Distill-Any-Depth-Base", validate=False
    )
    assert torch.isfinite(depth).all()
    assert int((depth == 0).sum().item()) == 0
    assert float(depth.min().item()) >= MIN_DEPTH_RESPONSE - 1e-9


def test_migraphx_deferred_validation_keeps_first_frames_and_samples(monkeypatch):
    monkeypatch.setenv("D2S_DEPTH_VALIDATION_INTERVAL", "5")
    provider = object.__new__(MIGraphXDepthProvider)
    provider.device = SimpleNamespace(type="cuda")
    provider._depth_validation_frame = 0
    flags = [provider._should_validate_depth_output() for _ in range(11)]
    assert flags == [True, True, False, False, False, True, False, False, False, False, True]


def test_migraphx_stream_ordered_postprocess_only_validates_sampled_frames(monkeypatch, tmp_path):
    monkeypatch.setenv("D2S_DEPTH_VALIDATION_INTERVAL", "60")
    provider = MIGraphXDepthProvider(
        device="cpu",
        onnx_path=tmp_path / "model_fp16_2x3.onnx",
    )
    flags = iter([True, True, False])
    monkeypatch.setattr(
        provider, "_should_validate_depth_output", lambda: next(flags)
    )
    provider._preprocessor_dtype = torch.float32
    predicted = torch.arange(6, dtype=torch.float32).reshape(1, 2, 3)

    class Engine:
        input_image_size = (2, 3)

        def __call__(self, _tensor):
            return predicted

    monkeypatch.setattr(provider, "load", lambda: Engine())
    seen: list[bool] = []

    def fake_postprocess(value, model_id, *, validate=True):
        seen.append(bool(validate))
        return value.reshape(1, 1, 2, 3).float()

    monkeypatch.setattr(migraphx_provider, "_postprocess_generic_depth", fake_postprocess)
    for _ in range(3):
        provider.predict_profile(torch.zeros(1, 3, 8, 12))

    assert seen == [True, True, False]
