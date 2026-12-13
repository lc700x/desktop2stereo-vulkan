"""Process termination after explicit native runtime cleanup."""

from __future__ import annotations

import os
import sys


def _terminate_current_process(exit_code: int) -> None:
    """Terminate without invoking DLL_PROCESS_DETACH callbacks."""
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.TerminateProcess.restype = wintypes.BOOL
    kernel32.TerminateProcess(kernel32.GetCurrentProcess(), exit_code)
    # TerminateProcess does not return for the current process. Keep a fallback
    # only for unusual intercepted configurations.
    os._exit(exit_code)


def finish_process(exit_code: int | None = 0) -> None:
    """Exit after the caller has released native resources.

    On Windows some native backends expose non-owning handles through pywin32.
    Interpreter shutdown can then call CloseHandle on an HMONITOR or another
    pseudo handle and fail the otherwise successful process with c0000008.
    The application performs explicit runtime teardown before this boundary,
    so bypassing Python's late module/object finalizers is the stable exit path.
    """
    code = 0 if exit_code is None else int(exit_code)
    try:
        sys.stdout.flush()
    except Exception:
        pass
    try:
        sys.stderr.flush()
    except Exception:
        pass
    if sys.platform == "win32":
        _terminate_current_process(code)
    raise SystemExit(code)
