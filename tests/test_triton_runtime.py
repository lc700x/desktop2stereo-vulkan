from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import torch

import stereo_runtime.triton_runtime as triton_runtime


def test_cached_triton_probe_skips_windows_compiler_discovery(monkeypatch) -> None:
    cached = triton_runtime.TritonRuntimeInfo(
        available=False,
        vendor="unknown",
        backend="unavailable",
        reason="cached",
        device="cpu",
        triton_version="test",
        torch_version="test",
        is_windows=True,
    )
    monkeypatch.setitem(triton_runtime._CACHE, "cpu", cached)
    monkeypatch.setattr(
        triton_runtime,
        "_ensure_windows_cc",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("unexpected compiler lookup")),
    )

    assert triton_runtime.probe_triton_runtime(torch.device("cpu")) is cached


def test_windows_compiler_discovery_is_cached_and_can_be_forced(monkeypatch) -> None:
    calls = []
    fake_os = SimpleNamespace(name="nt", environ={"CC": ""}, path=os.path)
    monkeypatch.setattr(triton_runtime, "os", fake_os)
    monkeypatch.setattr(triton_runtime, "_WINDOWS_CC_CHECKED", False)
    monkeypatch.setitem(
        sys.modules,
        "triton.windows_utils",
        SimpleNamespace(find_msvc=lambda **_kwargs: calls.append("probe") or ("msvc", None, None)),
    )

    triton_runtime._ensure_windows_cc()
    triton_runtime._ensure_windows_cc()
    assert calls == ["probe"]

    triton_runtime._ensure_windows_cc(force=True)
    assert calls == ["probe", "probe"]

    triton_runtime.clear_triton_probe_cache()
    triton_runtime._ensure_windows_cc()
    assert calls == ["probe", "probe", "probe"]


def test_triton_probe_launches_on_requested_cuda_device_then_restores_thread(monkeypatch) -> None:
    from contextlib import contextmanager

    current = 0
    launches = []

    @contextmanager
    def device_scope(device):
        nonlocal current
        previous, current = current, device.index
        try:
            yield
        finally:
            current = previous

    def launch(source, target, _size):
        launches.append(current)
        target.copy_(source + 1)

    class Kernel:
        def __getitem__(self, _grid):
            return launch

    zeros = torch.zeros
    monkeypatch.setattr(triton_runtime, "_CACHE", {})
    monkeypatch.setattr(triton_runtime, "_ensure_windows_cc", lambda **_kwargs: None)
    monkeypatch.setattr(triton_runtime, "_detect_gpu_vendor", lambda *_args: "nvidia")
    monkeypatch.setattr(triton_runtime, "_probe_kernel", Kernel(), raising=False)
    monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(__version__="test"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", device_scope)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: None)
    monkeypatch.setattr(torch, "zeros", lambda size, **kwargs: zeros(size, dtype=kwargs["dtype"]))

    result = triton_runtime.probe_triton_runtime("cuda:1")
    assert result.available and result.device == "cuda:1"
    assert current == 0
    assert triton_runtime.probe_triton_runtime("cuda").device == "cuda:0"
    assert launches == [1, 0]
