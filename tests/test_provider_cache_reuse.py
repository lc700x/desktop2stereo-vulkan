from __future__ import annotations

import os
import time
from pathlib import Path


class _FakePreprocessor:
    fixed_input_size = None

    def __init__(self, *_args, **_kwargs) -> None:
        pass

    def input_size(self, height: int, width: int) -> tuple[int, int]:
        return (height, width)


def test_native_tensorrt_build_engine_reuses_cached_plan(monkeypatch, tmp_path: Path) -> None:
    import stereo_runtime.providers.nvidia.tensorrt_native as native_module

    builds: list[tuple] = []

    class _FakeEngine:
        input_image_size = (294, 518)

        def __init__(self, engine_path, *, device, dtype, execution_slot_count):
            self.engine_path = engine_path

    def _fake_build(onnx_path, engine_path, **_kwargs):
        builds.append((Path(onnx_path), Path(engine_path)))
        Path(engine_path).write_bytes(b"trt")
        return Path(engine_path)

    monkeypatch.setattr(native_module, "ModelOnnxPreprocessor", _FakePreprocessor)
    monkeypatch.setattr(native_module, "ensure_tensorrt_dll_path", lambda: [])
    monkeypatch.setattr(native_module, "NativeTensorRtEngine", _FakeEngine)
    monkeypatch.setattr(native_module, "build_native_tensorrt_engine", _fake_build)

    onnx_path = tmp_path / "model_fp16_294x518.onnx"
    onnx_path.write_bytes(b"onnx")
    engine_path = tmp_path / "model_fp16_294x518.trt"
    engine_path.write_bytes(b"trt")

    cached = native_module.NativeTensorRtDepthProvider(
        device="cuda",
        onnx_path=onnx_path,
        engine_path=engine_path,
        build_engine=True,
        force_rebuild=False,
    )
    cached.load()
    assert builds == []

    rebuilt = native_module.NativeTensorRtDepthProvider(
        device="cuda",
        onnx_path=onnx_path,
        engine_path=engine_path,
        build_engine=True,
        force_rebuild=True,
    )
    rebuilt.load()
    assert len(builds) == 1

    stale_mtime = onnx_path.stat().st_mtime - 30.0
    os.utime(engine_path, (stale_mtime, stale_mtime))
    stale = native_module.NativeTensorRtDepthProvider(
        device="cuda",
        onnx_path=onnx_path,
        engine_path=engine_path,
        build_engine=True,
        force_rebuild=False,
    )
    stale._mark_rebuild_if_engine_stale()
    assert stale.force_rebuild is True

    engine_path.unlink()
    missing = native_module.NativeTensorRtDepthProvider(
        device="cuda",
        onnx_path=onnx_path,
        engine_path=engine_path,
        build_engine=True,
        force_rebuild=False,
    )
    missing.load()
    assert len(builds) == 2


def test_migraphx_build_graph_reuses_cached_graph(monkeypatch, tmp_path: Path) -> None:
    import stereo_runtime.providers.amd.migraphx as migraphx_module

    builds: list[tuple] = []

    class _FakeEngine:
        def __init__(self, graph_path, device):
            self.graph_path = graph_path
            self.device = device

    def _fake_build(onnx_path, graph_path, **_kwargs):
        builds.append((Path(onnx_path), Path(graph_path)))
        Path(graph_path).write_bytes(b"mgx")
        return Path(graph_path)

    monkeypatch.setattr(migraphx_module, "ModelOnnxPreprocessor", _FakePreprocessor)
    monkeypatch.setattr(migraphx_module, "MIGraphXEngine", _FakeEngine)
    monkeypatch.setattr(migraphx_module, "build_migraphx_graph", _fake_build)

    onnx_path = tmp_path / "model_fp16_294x518.onnx"
    onnx_path.write_bytes(b"onnx")
    time.sleep(0.01)
    graph_path = tmp_path / "model_fp16_294x518.mgx"
    graph_path.write_bytes(b"mgx")

    common = dict(
        device="cuda",
        onnx_path=onnx_path,
        graph_path=graph_path,
        model_id="distill-any-depth-base",
        model_name="Distill-Any-Depth-Base",
    )

    cached = migraphx_module.MIGraphXDepthProvider(build_graph=True, force_rebuild=False, **common)
    cached.load()
    assert builds == []

    rebuilt = migraphx_module.MIGraphXDepthProvider(build_graph=True, force_rebuild=True, **common)
    rebuilt.load()
    assert len(builds) == 1
