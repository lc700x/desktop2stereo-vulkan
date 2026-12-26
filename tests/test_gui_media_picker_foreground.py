from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest
from gui import handlers


@pytest.mark.parametrize(
    ("directory", "expected_property"),
    (
        (False, "$dialog.FileName"),
        (True, "$dialog.SelectedPath"),
    ),
)
def test_windows_media_picker_uses_foreground_owner(
    monkeypatch, tmp_path, directory, expected_property
):
    calls = []

    monkeypatch.setattr(handlers, "OS_NAME", "Windows")
    monkeypatch.setattr(
        handlers.shutil,
        "which",
        lambda executable: "powershell.exe" if executable == "powershell.exe" else None,
    )

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(stdout="C:/Videos/movie.mp4", stderr="", returncode=0)

    monkeypatch.setattr(handlers.subprocess, "run", fake_run)

    selected = handlers._native_media_picker(
        directory=directory,
        title="Select Media",
        initial_directory=str(tmp_path),
    )

    assert selected == "C:/Videos/movie.mp4"
    command, kwargs = calls[0]
    script = command[-1]
    assert "-STA" in command
    assert "$owner.TopMost = $true" in script
    assert "$owner.Show()" in script
    assert "$owner.Activate()" in script
    assert "$dialog.ShowDialog($owner)" in script
    assert "$owner.Close()" in script
    assert "$owner.Dispose()" in script
    assert expected_property in script
    assert kwargs["creationflags"]
    assert "[Console]::OutputEncoding" in script
    assert kwargs["encoding"] == "utf-8"


@pytest.mark.parametrize("directory", (False, True))
def test_media_picker_does_not_block_the_gui_event_loop(
    monkeypatch, tmp_path, directory
):
    picker_started = threading.Event()
    release_picker = threading.Event()
    picker_threads = []
    picker_calls = []
    main_thread = threading.get_ident()

    def fake_picker(**kwargs):
        picker_threads.append(threading.get_ident())
        picker_calls.append(kwargs)
        picker_started.set()
        release_picker.wait(0.5)

    monkeypatch.setattr(handlers, "_native_media_picker", fake_picker)

    class GUI:
        capture_mode_key = "File"
        _media_session_id = None
        locale = "EN"

        def _media_initial_directory(self):
            return str(tmp_path)

        def _set_media_source(self, _path):
            return False

        def save_and_run(self, _event):
            return None

    async def scenario():
        handler = (
            handlers.GUIHandlerMixin.on_media_open_folder
            if directory
            else handlers.GUIHandlerMixin.on_media_open_file
        )
        task = asyncio.create_task(handler(GUI()))
        await asyncio.sleep(0.05)
        assert picker_started.is_set()
        assert not task.done()
        release_picker.set()
        await asyncio.wait_for(task, timeout=1.0)

    asyncio.run(scenario())

    assert picker_threads
    assert picker_threads[0] != main_thread
    assert picker_calls[0]["directory"] is directory


@pytest.mark.skipif(handlers.OS_NAME != "Windows", reason="Windows PowerShell output encoding")
def test_windows_media_picker_returns_non_ascii_paths(monkeypatch):
    """The real PowerShell round trip, with a stand-in for the dialog."""
    path = "F:\\Videos\\\u4fa7\u8033\u503e\u542c.mp4"
    real_run = handlers.subprocess.run

    def run_without_dialog(command, **kwargs):
        script = handlers._WINDOWS_PICKER_UTF8_OUTPUT + "[Console]::Out.Write($env:D2S_PICKER_TITLE)"
        return real_run([*command[:-1], script], **kwargs)

    monkeypatch.setattr(handlers.subprocess, "run", run_without_dialog)

    assert handlers._native_media_picker(directory=False, title=path) == path
