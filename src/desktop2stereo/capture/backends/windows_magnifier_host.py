"""Monitor capture source for Windows builds without per-session WGC window exclusion.

The Windows Magnifier draws one monitor, without the excluded windows, into a host window
behind every other window, and WGC captures that host. Only the Magnifier applies the
exclusion, so other capture tools (Virtual Desktop, remote desktop) still see those windows.
"""

from __future__ import annotations

import ctypes
import functools
import threading
import time
from ctypes import wintypes

_WS_POPUP = 0x80000000
_WS_CHILD = 0x40000000
_WS_VISIBLE = 0x10000000
_WS_CLIPCHILDREN = 0x02000000
_WS_EX_TRANSPARENT = 0x20
_WS_EX_LAYERED = 0x80000
_WS_EX_NOACTIVATE = 0x08000000
_LWA_ALPHA = 0x2
_HWND_BOTTOM = 1
_SWP_NOACTIVATE = 0x10
_SWP_SHOWWINDOW = 0x40
_PM_REMOVE = 0x1
_MW_FILTERMODE_EXCLUDE = 0
# MagSetWindowSource normally blocks until the next display refresh. Pause only
# when it returns at once: a timer that oversleeps would cost frames at high rates.
_IMMEDIATE_RETURN_SECONDS = 0.001
_IDLE_PAUSE_SECONDS = 0.004
_MONITOR_CHECK_SECONDS = 1.0

_Transform = ctypes.c_float * 9


@functools.lru_cache(maxsize=1)
def _load_api():
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    dwmapi = ctypes.WinDLL("dwmapi")
    mag = ctypes.WinDLL("Magnification", use_last_error=True)
    hwnd, boolean, integer, unsigned = wintypes.HWND, wintypes.BOOL, ctypes.c_int, wintypes.UINT
    message = ctypes.POINTER(wintypes.MSG)
    prototypes = (
        (user32.CreateWindowExW, hwnd, (
            wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
            integer, integer, integer, integer, hwnd, wintypes.HMENU, wintypes.HINSTANCE, ctypes.c_void_p,
        )),
        (user32.DestroyWindow, boolean, (hwnd,)),
        (user32.IsWindow, boolean, (hwnd,)),
        (user32.UpdateWindow, boolean, (hwnd,)),
        (user32.SetLayeredWindowAttributes, boolean, (hwnd, wintypes.DWORD, wintypes.BYTE, wintypes.DWORD)),
        (user32.SetWindowPos, boolean, (hwnd, hwnd, integer, integer, integer, integer, unsigned)),
        (user32.PeekMessageW, boolean, (message, hwnd, unsigned, unsigned, unsigned)),
        (user32.TranslateMessage, boolean, (message,)),
        (user32.DispatchMessageW, ctypes.c_ssize_t, (message,)),
        (mag.MagInitialize, boolean, ()),
        (mag.MagUninitialize, boolean, ()),
        (mag.MagSetWindowTransform, boolean, (hwnd, ctypes.POINTER(_Transform))),
        (mag.MagSetWindowSource, boolean, (hwnd, wintypes.RECT)),
        (mag.MagSetWindowFilterList, boolean, (hwnd, wintypes.DWORD, integer, ctypes.POINTER(hwnd))),
        (mag.MagGetWindowFilterList, integer, (hwnd, ctypes.POINTER(wintypes.DWORD), integer, ctypes.POINTER(hwnd))),
    )
    for function, restype, argtypes in prototypes:
        function.restype = restype
        function.argtypes = list(argtypes)
    return user32, dwmapi, mag


def _require(succeeded, step: str) -> None:
    if not succeeded:
        raise OSError(f"{step} failed (Windows error {ctypes.get_last_error()})")


class MagnifierCaptureHost:
    """A live copy of one monitor, minus the excluded windows, as a window to capture.

    ``monitor_rect_provider`` returns ``(left, top, right, bottom)`` and
    ``excluded_handles_provider`` the HWNDs to leave out; both are re-read while
    running. ``on_failure(reason)`` is called from the host thread if the
    exclusion can no longer be confirmed; the host then stops drawing.
    """

    def __init__(self, monitor_rect_provider, excluded_handles_provider, on_failure) -> None:
        self._monitor_rect_provider = monitor_rect_provider
        self._excluded_handles_provider = excluded_handles_provider
        self._on_failure = on_failure
        self._ready = threading.Event()
        self._quit = threading.Event()
        self._error: str | None = None
        self._thread = threading.Thread(target=self._run, name="d2s-magnifier", daemon=True)
        self.hwnd = 0

    def start(self) -> int:
        """Create the host window and return its HWND; raise ``RuntimeError`` if it cannot."""
        self._thread.start()
        if not self._ready.wait(5.0):
            self._error = "the Magnifier host did not start"
        if self._error is not None:
            self.stop()
            raise RuntimeError(self._error)
        return self.hwnd

    def stop(self) -> None:
        self._quit.set()
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(2.0)

    def _run(self) -> None:
        user32 = mag = host = None
        try:
            user32, dwmapi, mag = _load_api()
            _require(mag.MagInitialize(), "MagInitialize")
            rect = self._monitor_rect_provider()
            if rect is None:
                raise OSError("the captured monitor was not found")
            left, top, right, bottom = rect
            width, height = right - left, bottom - top
            # Layered and transparent, so the mouse passes through to the desktop.
            host = user32.CreateWindowExW(
                _WS_EX_TRANSPARENT | _WS_EX_LAYERED, "Static", "Desktop2Stereo capture",
                _WS_POPUP | _WS_CLIPCHILDREN, left, top, width, height, None, None, None, None,
            )
            _require(host, "creating the capture host window")
            _require(user32.SetLayeredWindowAttributes(host, 0, 255, _LWA_ALPHA), "making the host opaque")
            magnifier = user32.CreateWindowExW(
                _WS_EX_TRANSPARENT | _WS_EX_NOACTIVATE, "Magnifier", "", _WS_CHILD | _WS_VISIBLE,
                0, 0, width, height, host, None, None, None,
            )
            _require(magnifier, "creating the Magnifier control")
            identity = _Transform(1, 0, 0, 0, 1, 0, 0, 0, 1)
            _require(mag.MagSetWindowTransform(magnifier, ctypes.byref(identity)), "MagSetWindowTransform")
            self._apply_exclusions(user32, mag, host, magnifier)
            _require(mag.MagSetWindowSource(magnifier, wintypes.RECT(*rect)), "MagSetWindowSource")
            _require(
                user32.SetWindowPos(host, _HWND_BOTTOM, left, top, width, height,
                                    _SWP_NOACTIVATE | _SWP_SHOWWINDOW),
                "placing the host window",
            )
            user32.UpdateWindow(host)
            dwmapi.DwmFlush()
            self.hwnd = int(host)
            self._ready.set()

            message = wintypes.MSG()
            next_monitor_check = 0.0
            while not self._quit.is_set():
                started = time.perf_counter()
                if started >= next_monitor_check:
                    next_monitor_check = started + _MONITOR_CHECK_SECONDS
                    current = self._monitor_rect_provider()
                    if current is not None and current != rect:
                        rect = current
                        left, top, right, bottom = rect
                        width, height = right - left, bottom - top
                        user32.SetWindowPos(host, _HWND_BOTTOM, left, top, width, height, _SWP_NOACTIVATE)
                        user32.SetWindowPos(magnifier, None, 0, 0, width, height, _SWP_NOACTIVATE)
                self._apply_exclusions(user32, mag, host, magnifier)
                _require(mag.MagSetWindowSource(magnifier, wintypes.RECT(*rect)), "MagSetWindowSource")
                while user32.PeekMessageW(ctypes.byref(message), None, 0, 0, _PM_REMOVE):
                    user32.TranslateMessage(ctypes.byref(message))
                    user32.DispatchMessageW(ctypes.byref(message))
                if time.perf_counter() - started < _IMMEDIATE_RETURN_SECONDS:
                    self._quit.wait(_IDLE_PAUSE_SECONDS)
        except Exception as exc:  # noqa: BLE001 - any failure must fall back, not end capture
            self._error = f"{type(exc).__name__}: {exc}"
            if self._ready.is_set() and not self._quit.is_set():
                self._on_failure(self._error)
        finally:
            self._ready.set()
            if host:
                user32.DestroyWindow(host)
            if mag is not None:
                mag.MagUninitialize()

    def _apply_exclusions(self, user32, mag, host, magnifier) -> None:
        """Set the exclude list and confirm it: an unfiltered frame would feed back."""
        handles = [host] + [
            int(handle) for handle in self._excluded_handles_provider() if user32.IsWindow(int(handle))
        ]
        wanted = (wintypes.HWND * len(handles))(*handles)
        _require(
            mag.MagSetWindowFilterList(magnifier, _MW_FILTERMODE_EXCLUDE, len(handles), wanted),
            "MagSetWindowFilterList",
        )
        mode = wintypes.DWORD()
        configured = (wintypes.HWND * len(handles))()
        count = mag.MagGetWindowFilterList(magnifier, ctypes.byref(mode), len(handles), configured)
        if count != len(handles) or mode.value != _MW_FILTERMODE_EXCLUDE or set(configured) != set(wanted):
            raise OSError("the Magnifier did not keep the window exclusion list")
