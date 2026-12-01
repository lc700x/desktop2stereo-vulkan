import asyncio
import ctypes
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gui import process as gui_process
from viewer.vulkan_local_viewer import VulkanLocalViewer, VulkanLocalViewerConfig


def test_windowed_xr_preview_does_not_pass_a_null_glfw_monitor_to_workarea():
    viewer = VulkanLocalViewer(VulkanLocalViewerConfig(match_frame_aspect=True))
    viewer.window = object()
    null_monitor = ctypes.POINTER(ctypes.c_int)()
    primary = object()
    workarea = Mock(return_value=(0, 0, 1920, 1080))
    viewer.glfw = SimpleNamespace(
        get_window_monitor=lambda _window: null_monitor,
        get_monitors=lambda: [null_monitor, primary],
        get_monitor_workarea=workarea,
        get_window_size=lambda _window: (960, 540),
        get_window_pos=lambda _window: (0, 0),
        set_window_size=Mock(),
        set_window_pos=Mock(),
    )

    viewer._match_window_to_frame_size(1920, 1080)

    workarea.assert_called_once_with(primary)


@pytest.mark.parametrize("request_fails", [False, True])
def test_windows_openxr_stop_does_not_terminate_the_graphics_process(monkeypatch, tmp_path, request_fails):
    async def stop():
        request = tmp_path / "stop.request"
        if request_fails:
            request.mkdir()
        child = SimpleNamespace(
            pid=42,
            returncode=None,
            wait=AsyncMock(side_effect=[asyncio.TimeoutError, 0]),
            terminate=Mock(),
        )
        gui = SimpleNamespace(
            _stopping=False,
            _closed=False,
            _proc_lock=asyncio.Lock(),
            process=child,
            run_mode_key="OpenXR Link",
            locale="EN",
            _refresh_stop_button_label=Mock(),
            _kill_process_tree=AsyncMock(),
            _set_running_ui=Mock(),
            set_status=Mock(),
            _diag=Mock(),
        )
        monkeypatch.setattr(gui_process, "OS_NAME", "Windows")
        monkeypatch.setattr(gui_process, "STOP_REQUEST_FILE", str(request))
        monkeypatch.setattr(gui_process, "LOG_DIR", str(tmp_path))
        monkeypatch.setattr(gui_process, "shutdown_event", asyncio.Event())
        monkeypatch.setattr(gui_process, "_set_console_quick_edit", Mock())
        monkeypatch.setattr(gui_process, "_release_file_log_handler", Mock())

        await gui_process.GUIProcessMixin._async_stop(gui)

        child.terminate.assert_not_called()
        gui._kill_process_tree.assert_not_called()
        if request_fails:
            assert gui.process is child
            assert not gui._stopping
        else:
            assert request.read_text(encoding="utf-8") == "42"
            assert child.wait.await_count == 2
            gui._set_running_ui.assert_called_once_with(False)

    asyncio.run(stop())
