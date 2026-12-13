from __future__ import annotations

import json
import os
import runpy
import sys
import types
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _restore_vulkan_loader_environment():
    names = ("VK_DRIVER_FILES", "VK_ICD_FILENAMES")
    original = {name: os.environ.get(name) for name in names}
    yield
    for name, value in original.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def _adapter_module():
    path = Path(__file__).resolve().parents[1] / "src/desktop2stereo/utils/vulkan_adapter.py"
    return runpy.run_path(str(path))


def _torch_stub(*, cuda=True, hip=None):
    return types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: cuda),
        version=types.SimpleNamespace(hip=hip),
    )


def _write_driver(root: Path, folder: str = "nv_dispsi.inf_amd64_test") -> Path:
    driver = (
        root
        / "System32"
        / "DriverStore"
        / "FileRepository"
        / folder
        / "nvoglv64.dll"
    )
    driver.parent.mkdir(parents=True)
    driver.write_bytes(b"driver")
    return driver


def test_pin_vulkan_driver_to_cuda_device(monkeypatch, tmp_path):
    module = _adapter_module()
    driver = _write_driver(tmp_path)
    monkeypatch.setattr(module["sys"], "platform", "win32")
    monkeypatch.setattr(module["tempfile"], "gettempdir", lambda: str(tmp_path / "temp"))
    monkeypatch.setitem(module["pin_vulkan_driver_to_cuda_device"].__globals__, "_nvidia_has_active_display", lambda: True)
    monkeypatch.setenv("SystemRoot", str(tmp_path))
    monkeypatch.setitem(sys.modules, "torch", _torch_stub())
    monkeypatch.delenv("VK_DRIVER_FILES", raising=False)
    monkeypatch.delenv("VK_ICD_FILENAMES", raising=False)

    manifest = module["pin_vulkan_driver_to_cuda_device"]()

    assert manifest is not None
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert Path(payload["ICD"]["library_path"]) == driver
    assert module["os"].environ["VK_DRIVER_FILES"] == str(manifest)
    assert module["os"].environ["VK_ICD_FILENAMES"] == str(manifest)


def test_existing_vulkan_driver_override_is_preserved(monkeypatch, tmp_path):
    module = _adapter_module()
    existing = tmp_path / "custom_icd.json"
    monkeypatch.setenv("VK_DRIVER_FILES", str(existing))
    monkeypatch.delenv("VK_ICD_FILENAMES", raising=False)

    assert module["pin_vulkan_driver_to_cuda_device"]() == existing


def test_auto_pin_skips_when_nvidia_has_no_active_display(monkeypatch, tmp_path):
    module = _adapter_module()
    _write_driver(tmp_path)
    monkeypatch.setattr(module["sys"], "platform", "win32")
    monkeypatch.setenv("SystemRoot", str(tmp_path))
    monkeypatch.setitem(sys.modules, "torch", _torch_stub())
    monkeypatch.delenv("VK_DRIVER_FILES", raising=False)
    monkeypatch.delenv("VK_ICD_FILENAMES", raising=False)
    monkeypatch.delenv("D2S_NVIDIA_VULKAN_ICD", raising=False)
    monkeypatch.setitem(module["pin_vulkan_driver_to_cuda_device"].__globals__, "_nvidia_has_active_display", lambda: False)

    assert module["pin_vulkan_driver_to_cuda_device"]() is None


def test_forced_pin_ignores_display_attachment(monkeypatch, tmp_path):
    module = _adapter_module()
    _write_driver(tmp_path)
    monkeypatch.setattr(module["sys"], "platform", "win32")
    monkeypatch.setattr(module["tempfile"], "gettempdir", lambda: str(tmp_path / "temp"))
    monkeypatch.setenv("SystemRoot", str(tmp_path))
    monkeypatch.setenv("D2S_NVIDIA_VULKAN_ICD", "force")
    monkeypatch.setitem(sys.modules, "torch", _torch_stub())
    monkeypatch.delenv("VK_DRIVER_FILES", raising=False)
    monkeypatch.delenv("VK_ICD_FILENAMES", raising=False)
    monkeypatch.setitem(module["pin_vulkan_driver_to_cuda_device"].__globals__, "_nvidia_has_active_display", lambda: False)

    assert module["pin_vulkan_driver_to_cuda_device"]() is not None


@pytest.mark.parametrize(
    "device_available, hip_version",
    ((False, None), (True, "7.16.26332")),
)
def test_rocm_and_unavailable_cuda_do_not_change_vulkan_driver(
    monkeypatch, tmp_path, device_available, hip_version
):
    module = _adapter_module()
    _write_driver(tmp_path)
    monkeypatch.setattr(module["sys"], "platform", "win32")
    monkeypatch.setattr(
        module["tempfile"],
        "gettempdir",
        lambda: str(tmp_path / "temp"),
    )
    monkeypatch.setenv("SystemRoot", str(tmp_path))
    monkeypatch.setitem(
        sys.modules,
        "torch",
        _torch_stub(cuda=device_available, hip=hip_version),
    )
    monkeypatch.delenv("VK_DRIVER_FILES", raising=False)
    monkeypatch.delenv("VK_ICD_FILENAMES", raising=False)

    assert module["pin_vulkan_driver_to_cuda_device"]() is None
    assert "VK_DRIVER_FILES" not in module["os"].environ
    assert "VK_ICD_FILENAMES" not in module["os"].environ
