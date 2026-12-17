import runpy
import sys
import types
from pathlib import Path


def _device_module():
    path = Path(__file__).resolve().parents[1] / "src/desktop2stereo/utils/device.py"
    return runpy.run_path(str(path))["get_device"]


def _torch_stub(*, cuda_count=2, hip=None):
    return types.SimpleNamespace(
        device=lambda value: value,
        version=types.SimpleNamespace(hip=hip),
        cuda=types.SimpleNamespace(
            is_available=lambda: cuda_count > 0,
            device_count=lambda: cuda_count,
            get_device_name=lambda index: f"GPU {index}",
        ),
        backends=types.SimpleNamespace(
            mps=types.SimpleNamespace(is_available=lambda: False),
        ),
        xpu=types.SimpleNamespace(is_available=lambda: False),
    )


def test_selected_nvidia_device_keeps_its_cuda_ordinal(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _torch_stub(cuda_count=2))
    monkeypatch.delitem(sys.modules, "torch_directml", raising=False)

    device, description = _device_module()(1)

    assert device == "cuda:1"
    assert description == "Using CUDA device: GPU 1"


def test_cuda_ordinal_accounts_for_directml_devices_in_ui_order(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _torch_stub(cuda_count=2))
    directml = types.SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 2,
        device=lambda index: f"directml:{index}",
        device_name=lambda index: f"DirectML GPU {index}",
    )
    monkeypatch.setitem(sys.modules, "torch_directml", directml)

    device, description = _device_module()(3)

    assert device == "cuda:1"
    assert description == "Using CUDA device: GPU 1"


def test_selected_rocm_device_reports_rocm_description(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _torch_stub(cuda_count=1, hip="7.16"))
    monkeypatch.delitem(sys.modules, "torch_directml", raising=False)

    device, description = _device_module()(0)

    assert device == "cuda:0"
    assert description == "Using ROCm device: GPU 0"


def test_gui_device_inventory_labels_rocm_and_accepts_both_gpu_prefixes(monkeypatch):
    from gui import devices as gui_devices

    monkeypatch.setitem(sys.modules, "torch", _torch_stub(cuda_count=1, hip="7.16"))
    monkeypatch.delitem(sys.modules, "torch_directml", raising=False)

    devices, is_rocm = gui_devices.get_devices()
    assert is_rocm is True
    assert devices[0]["name"].startswith("ROCm 0:")

    monkeypatch.setattr(gui_devices, "IS_ROCM", True)
    assert gui_devices.is_gpu_device_label("ROCm 0: AMD Radeon RX 9060 XT")
    assert gui_devices.is_gpu_device_label("CUDA 0: legacy test label")
    assert gui_devices.is_rocm_device_label("ROCm 0: AMD Radeon RX 9060 XT")
    assert gui_devices.is_rocm_device_label("CUDA 0: legacy ROCm label")
    assert not gui_devices.is_gpu_device_label("CPU")
