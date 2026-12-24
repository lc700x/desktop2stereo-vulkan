from __future__ import annotations

import threading
from types import SimpleNamespace

from app_runtime.runtime_entry import _run_desktop_preview


def test_desktop_preview_waits_for_openxr_initialization() -> None:
    presenter = SimpleNamespace(_initialized=False)
    opened = threading.Event()
    stop = threading.Event()
    thread = threading.Thread(
        target=_run_desktop_preview,
        args=(presenter,),
        kwargs={"run_viewer": lambda **_kwargs: opened.set(), "shutdown_event": stop},
    )
    thread.start()

    assert not opened.wait(0.3)
    presenter._initialized = True
    assert opened.wait(2.0)
    thread.join(2.0)


def test_desktop_preview_is_not_opened_when_stopped_first() -> None:
    opened = []
    stop = threading.Event()
    stop.set()

    _run_desktop_preview(SimpleNamespace(), run_viewer=lambda **_kwargs: opened.append(True), shutdown_event=stop)

    assert not opened
