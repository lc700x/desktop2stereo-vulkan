from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

from gui import capture_sources


def test_gui_default_keeps_cuda_capture(monkeypatch):
    monkeypatch.setattr(capture_sources.devices_module, "DEVICES", {0: {"name": "CUDA 0: RTX"}})
    monkeypatch.setattr(capture_sources.devices_module, "IS_ROCM", False)

    assert capture_sources.get_default_windows_capture_tool() == "WindowsCaptureCUDA"


def test_gui_default_uses_windows_capture_without_cuda(monkeypatch):
    monkeypatch.setattr(capture_sources.devices_module, "DEVICES", {0: {"name": "CPU"}})
    monkeypatch.setattr(capture_sources.devices_module, "IS_ROCM", False)

    assert capture_sources.get_default_windows_capture_tool() == "WindowsCapture"


def test_primary_monitor_discovery_detaches_non_owning_hmonitor(monkeypatch):
    class MonitorHandle:
        detached = False

        def Detach(self):
            self.detached = True

    handle = MonitorHandle()
    monitor = SimpleNamespace(
        MonitorFromPoint=lambda *_args: handle,
        GetMonitorInfo=lambda _handle: {"Monitor": (0, 0, 1920, 1080)},
    )
    win32con = SimpleNamespace(MONITOR_DEFAULTTOPRIMARY=2)

    class ScreenCapture:
        monitors = [None, {"left": 0, "top": 0}]

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    mss_module = ModuleType("mss")
    mss_module.mss = ScreenCapture
    monkeypatch.setattr(capture_sources, "OS_NAME", "Windows")
    monkeypatch.setitem(sys.modules, "win32api", monitor)
    monkeypatch.setitem(sys.modules, "win32con", win32con)
    monkeypatch.setitem(sys.modules, "mss", mss_module)

    assert capture_sources.get_primary_monitor_index() == 1
    assert handle.detached
