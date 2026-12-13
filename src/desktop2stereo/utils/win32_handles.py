"""Helpers for Windows handles returned as pywin32 ``PyHANDLE`` objects."""

from __future__ import annotations

from typing import Any


def detach_win32_handle(handle: Any) -> None:
    """Release ownership without closing a non-kernel handle.

    ``user32`` returns monitor and device-context handles that are not valid
    inputs to ``CloseHandle``. pywin32 wraps some of them in ``PyHANDLE`` and
    otherwise attempts to close them during garbage collection, which raises
    ``c0000008`` and can crash interpreter shutdown.
    """
    if not handle:
        return
    detach = getattr(handle, "Detach", None)
    if callable(detach):
        detach()
