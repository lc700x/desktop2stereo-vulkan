from __future__ import annotations

import pytest

from utils import process_exit


class _FlushRecorder:
    def __init__(self):
        self.flush_count = 0

    def flush(self):
        self.flush_count += 1


def test_windows_finish_process_flushes_and_bypasses_interpreter_finalizers(monkeypatch):
    class ProcessExit(Exception):
        pass

    stdout = _FlushRecorder()
    stderr = _FlushRecorder()
    exits = []

    def terminate(code):
        exits.append(code)
        raise ProcessExit

    monkeypatch.setattr(process_exit.sys, "platform", "win32")
    monkeypatch.setattr(process_exit.sys, "stdout", stdout)
    monkeypatch.setattr(process_exit.sys, "stderr", stderr)
    monkeypatch.setattr(process_exit, "_terminate_current_process", terminate)

    with pytest.raises(ProcessExit):
        process_exit.finish_process(7)

    assert stdout.flush_count == 1
    assert stderr.flush_count == 1
    assert exits == [7]


def test_non_windows_finish_process_preserves_system_exit(monkeypatch):
    monkeypatch.setattr(process_exit.sys, "platform", "linux")
    monkeypatch.setattr(process_exit.sys, "stdout", _FlushRecorder())
    monkeypatch.setattr(process_exit.sys, "stderr", _FlushRecorder())

    with pytest.raises(SystemExit) as exc:
        process_exit.finish_process(None)

    assert exc.value.code == 0
