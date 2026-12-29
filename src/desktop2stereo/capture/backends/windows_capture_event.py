from __future__ import annotations

import ctypes
import os
import platform
import sys
import threading
import time
from ctypes import wintypes
from dataclasses import replace

from capture.types import FrameCopyMode, capture_frame_from_raw, native_resource_contract


CAPTURE_CURSOR_DELAY_S = 0.2
CAPTURE_GAP_LOG_LIMIT = 3
# A Magnifier capture that stays entirely black this long does not work on this GPU.
MAGNIFIER_BLACK_FRAME_LIMIT = 60
_PENDING_CAPTURE_GAP_LOGS = []
_PENDING_CAPTURE_GAP_LOCK = threading.Lock()
_CAPTURE_GAP_DEFER_RELEASED = False


def _env_bool(name):
    value = os.environ.get(name)
    if value is None:
        return None
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _env_int(name):
    value = os.environ.get(name)
    if value is None or str(value).strip() == "":
        return None
    return int(value)


def _emit_capture_gap_log(line: str) -> None:
    print(line, flush=True)


def flush_pending_capture_gap_logs() -> None:
    global _CAPTURE_GAP_DEFER_RELEASED
    with _PENDING_CAPTURE_GAP_LOCK:
        pending = list(_PENDING_CAPTURE_GAP_LOGS)
        _PENDING_CAPTURE_GAP_LOGS.clear()
        _CAPTURE_GAP_DEFER_RELEASED = True
    for line in pending:
        _emit_capture_gap_log(line)


def _defer_capture_gap_log(line: str) -> bool:
    if not _env_bool("D2S_DEFER_CAPTURE_GAP_UNTIL_OPENXR_PROJECTION"):
        return False
    with _PENDING_CAPTURE_GAP_LOCK:
        if _CAPTURE_GAP_DEFER_RELEASED:
            return False
        _PENDING_CAPTURE_GAP_LOGS.append(line)
    return True


def _fps_to_minimum_update_interval_ms(fps, *, software_paced=False):
    try:
        fps_value = int(fps)
    except (TypeError, ValueError):
        return None
    if fps_value <= 0:
        return None
    # WGC and the GPU wrapper both pace before delivery. Give them half a
    # period of headroom when D2S owns the output cap, so scheduler jitter
    # near a display tick cannot make two independent gates discard it.
    period_ms = 500 if software_paced else 1000
    return max(1, period_ms // fps_value)


def _software_throttle_enabled(capture_tool):
    override = _env_bool("D2S_WGC_SOFTWARE_THROTTLE")
    if override is not None:
        return bool(override)
    # CUDA WGC callbacks already follow display updates. A second application
    # cadence gate discards otherwise valid frames on NVIDIA systems.
    return False


def _windows_capture_kwargs(config, capture_tool, *, include_window_exclusion=True):
    if config.capture_mode == "Window":
        kwargs = {"window_name": config.window_title}
    else:
        kwargs = {"monitor_index": config.monitor_index}
    kwargs["cursor_capture"] = bool(getattr(config, "cursor_capture", True))
    if capture_tool in {"WindowsCaptureCUDA", "WindowsCaptureROCm"}:
        software_paced = _software_throttle_enabled(capture_tool)
        optional = {
            "minimum_update_interval": _fps_to_minimum_update_interval_ms(
                config.fps, software_paced=software_paced
            ) if capture_tool == "WindowsCaptureROCm" or software_paced else None,
        }
        handles_provider = getattr(config, "excluded_window_handles_provider", None)
        if include_window_exclusion and callable(handles_provider):
            optional["excluded_window_handles"] = list(handles_provider())
        device_id = getattr(config, "device_id", None)
        if device_id is not None:
            optional["device_id"] = int(device_id)
        output_buffer_count = _env_int("D2S_WGC_OUTPUT_BUFFER_COUNT") or 6
        if capture_tool == "WindowsCaptureCUDA":
            reuse_output_buffer = _env_bool("D2S_WGC_REUSE_OUTPUT_BUFFER")
            optional.update(
                # Pool by default: allocating a 4K BGRA tensor on every WGC
                # callback is both slower and more fragmented than reusing a
                # small bounded ring. The CUDA bridge waits on the consumer
                # stream before it overwrites a recycled slot.
                reuse_output_buffer=(
                    True if reuse_output_buffer is None else bool(reuse_output_buffer)
                ),
                output_buffer_count=output_buffer_count,
            )
        else:
            # The bundled ROCm wrapper owns the HIP bridge. It preallocates a
            # pool per shared D3D11 texture and applies the same consumer-stream
            # backpressure when a slot wraps around.
            optional["output_buffer_count"] = output_buffer_count
        kwargs.update({key: value for key, value in optional.items() if value is not None})
    return kwargs


class _LegacyNativeCaptureCompat:
    """Forward a wrapper's native calls after dropping unsupported cursor args."""

    def __init__(self, native_capture):
        self._native_capture = native_capture
        self._d2s_legacy_cursor_compat = True

    def __call__(self, *args, **kwargs):
        kwargs.pop("cursor_capture", None)
        return self._native_capture(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._native_capture, name)


def _install_legacy_native_cursor_compat(capture_cls):
    """Handle Python wrappers that still forward cursor_capture to old binaries.

    Some bundled wc_rocm/wc_cuda Python wrappers accept ``cursor_capture``
    themselves, then unconditionally forward it to an older native module.
    Removing the outer keyword alone therefore re-raises the same TypeError.
    Install a module-local proxy so the wrapper's inner constructor can omit
    only that unsupported keyword while retaining all other native options.
    """
    module = sys.modules.get(getattr(capture_cls, "__module__", ""))
    native_capture = getattr(module, "_NativeWcCapture", None)
    if native_capture is None or getattr(native_capture, "_d2s_legacy_cursor_compat", False):
        return False
    module._NativeWcCapture = _LegacyNativeCaptureCompat(native_capture)
    return True


def _create_windows_capture(capture_cls, kwargs):
    """Create a WGC capture, falling back when the native binding lacks cursor support."""
    try:
        return capture_cls(**kwargs), bool(kwargs.get("cursor_capture", False))
    except TypeError as exc:
        if "cursor_capture" not in str(exc):
            raise
        print(
            "[capture_loop] native binding has no cursor_capture support; "
            "continuing without native cursor capture",
            flush=True,
        )
        _install_legacy_native_cursor_compat(capture_cls)
        fallback_kwargs = dict(kwargs)
        fallback_kwargs.pop("cursor_capture", None)
        return capture_cls(**fallback_kwargs), False


def _capture_monitor_rect(monitor_index):
    if os.name != "nt":
        return None
    try:
        monitors = []

        def _enumerate_monitor(_handle, _hdc, rect_ptr, _lparam):
            if rect_ptr:
                rect = rect_ptr.contents
                monitors.append(
                    (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))
                )
            return True

        callback_type = ctypes.WINFUNCTYPE(
            wintypes.BOOL,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(wintypes.RECT),
            wintypes.LPARAM,
        )
        callback = callback_type(_enumerate_monitor)
        if not ctypes.windll.user32.EnumDisplayMonitors(None, None, callback, 0):
            return None
        index = max(0, int(monitor_index or 1) - 1)
        return monitors[index] if index < len(monitors) else None
    except Exception:
        return None


def _cursor_position_uv(monitor_rect):
    if os.name != "nt" or monitor_rect is None:
        return None
    try:
        point = wintypes.POINT()
        if not ctypes.windll.user32.GetCursorPos(ctypes.byref(point)):
            return None
        left, top, right, bottom = monitor_rect
        width = right - left
        height = bottom - top
        if (
            width <= 0
            or height <= 0
            or point.x < left
            or point.x >= right
            or point.y < top
            or point.y >= bottom
        ):
            return None
        return ((point.x - left) / width, (point.y - top) / height)
    except Exception:
        return None


def _load_windows_capture(capture_tool):
    if capture_tool == "WindowsCaptureROCm":
        from wc_rocm import WindowsCapture, Frame, InternalCaptureControl
    elif capture_tool == "WindowsCaptureCUDA":
        from wc_cuda import WindowsCapture, Frame, InternalCaptureControl
    else:
        from windows_capture import WindowsCapture, Frame, InternalCaptureControl
    return WindowsCapture, Frame, InternalCaptureControl



def _event_capture_device(capture_tool):
    if capture_tool == "WindowsCaptureCUDA":
        return "cuda"
    if capture_tool == "WindowsCaptureROCm":
        return "rocm"
    return "cpu"


def _capture_adapter_luid(capture_tool, device_id=0):
    try:
        if capture_tool == "WindowsCaptureROCm":
            from wc_rocm import get_luid
            backend = "ROCm"
        elif capture_tool == "WindowsCaptureCUDA":
            from wc_cuda import get_luid
            backend = "CUDA"
        else:
            return 0, "capture backend has no GPU adapter identity provider"

        luid = get_luid(int(device_id))
        if isinstance(luid, (tuple, list)) and len(luid) == 2:
            low, high = (int(value) & 0xFFFFFFFF for value in luid)
            packed = (high << 32) | low
            return (packed, None) if packed else (0, f"{backend} adapter LUID is unavailable")
        packed = int(luid or 0)
        return (packed, None) if packed else (0, f"{backend} adapter LUID is unavailable")
    except Exception as exc:  # noqa: BLE001 - unresolved identity requires compatibility capture.
        return 0, f"{capture_tool} adapter identity lookup failed: {type(exc).__name__}: {exc}"


def _rocm_capture_adapter_luid(device_id=0):
    return _capture_adapter_luid("WindowsCaptureROCm", device_id)


def _copy_frame_buffer(frame_buffer, capture_tool, *, gpu_required=False):
    device = _event_capture_device(capture_tool)
    if gpu_required and device not in {"cuda", "rocm"}:
        raise RuntimeError(f"GPU capture required, but {capture_tool} produces CPU frames")
    if device in ("cuda", "rocm") and not _env_bool("D2S_WGC_COPY_FRAME_BUFFER"):
        return frame_buffer, FrameCopyMode.GPU_TENSOR, device
    prefer_clone = device in ("cuda", "rocm")
    if prefer_clone and hasattr(frame_buffer, "clone"):
        return frame_buffer.clone(), FrameCopyMode.CLONE, device
    if hasattr(frame_buffer, "copy"):
        return frame_buffer.copy(), FrameCopyMode.COPY, device
    return frame_buffer.clone(), FrameCopyMode.CLONE, device


def _borrow_native_resource(frame_buffer):
    """Borrow an exposed WGC/D3D11 resource without changing CPU compatibility.

    windows-capture packages differ by release. Some expose a D3D11 texture
    through a property or accessor while older releases expose only a CPU
    frame buffer. The resource is retained in CapturedFrame for a downstream
    consumer and is never reported as zero-copy until that consumer verifies
    the same adapter, format and synchronization contract.
    """
    for attribute in (
        "d3d11_texture",
        "native_texture",
        "texture",
        "resource",
        "get_d3d11_texture",
        "get_native_texture",
    ):
        try:
            value = getattr(frame_buffer, attribute, None)
            value = value() if callable(value) else value
        except Exception:
            continue
        if value is None or value is frame_buffer:
            continue
        kind = str(
            getattr(value, "resource_kind", "")
            or getattr(value, "kind", "")
            or type(value).__name__
        ).lower()
        if any(token in kind for token in ("d3d", "texture", "gpu", "dxgi")):
            return value
    return None


def _setup_dpi_awareness():
    from windows_dpi import set_per_monitor_dpi_v2

    set_per_monitor_dpi_v2()


class WindowsCaptureEventRunner:
    def __init__(self, config):
        self.config = config
        self.capture_tool = config.capture_tool or "WindowsCapture"
        self._capture_started_event = threading.Event()
        self._keyboard_thread = None
        self._session = None
        self._control = None
        self._fps_last_log = 0.0
        self._fps_frames = 0
        self._fps_copy_seconds = 0.0
        self._fps_enqueue_seconds = 0.0
        self._fps_handler_seconds = 0.0
        self._last_frame_ts = 0.0
        self._capture_gap_logs = 0
        self._software_frame_due = 0.0
        self._software_pacing_fps = 0
        self._software_limited_frames = 0
        self._replay_lock = threading.Lock()
        self._frame_publish_lock = (
            threading.Lock()
            if self.capture_tool in {"WindowsCaptureCUDA", "WindowsCaptureROCm"}
            else None
        )
        self._replay_frame = None
        self._capture_frame_id = 0
        self._last_capture_ts = 0.0
        self._last_frame_emit_ts = 0.0
        self._replay_thread = None
        self._capture_monitor_rect = None
        self._capture_adapter_luid = 0
        self._window_exclusion_disabled = False
        self._window_exclusion_fallback_logged = False
        self._magnifier = None
        self._magnifier_wanted = False
        self._magnifier_active = False
        self._magnifier_confirmed = False
        self._magnifier_black_frames = 0
        self._restart_session = False

    @property
    def session(self):
        return self._session

    @property
    def control(self):
        return self._control

    def stop(self):
        if self._control is not None:
            self._control.stop()
        elif self._session is not None and hasattr(self._session, "stop"):
            self._session.stop()

    def _fallback_window_exclusion(self, reason: str, *, allow_magnifier: bool = True) -> None:
        if self._window_exclusion_disabled:
            return
        self._window_exclusion_disabled = True
        if allow_magnifier and self._magnifier_eligible():
            self._magnifier_wanted = True
            print(
                "[WindowCapture] Per-session WGC exclusion is unavailable on Windows "
                f"{platform.version()} ({reason}); using the Windows Magnifier",
                flush=True,
            )
            return
        self._apply_global_window_exclusion(reason)

    def _apply_global_window_exclusion(self, reason: str) -> None:
        callback = getattr(self.config, "on_window_exclusion_fallback", None)
        if callable(callback):
            callback(reason)
        elif not self._window_exclusion_fallback_logged:
            self._window_exclusion_fallback_logged = True
            print(
                "[WindowCapture] Per-session WGC exclusion is unavailable; "
                f"using global capture exclusion ({reason})",
                flush=True,
            )

    def _magnifier_eligible(self) -> bool:
        return bool(
            self.capture_tool in {"WindowsCaptureCUDA", "WindowsCaptureROCm"}
            and self.config.capture_mode == "Monitor"
            and callable(getattr(self.config, "excluded_window_handles_provider", None))
        )

    def _set_magnifier_active(self, active: bool) -> None:
        if active == self._magnifier_active:
            return
        self._magnifier_active = active
        callback = getattr(self.config, "on_magnifier_capture", None)
        if callable(callback):
            callback(active)

    def _start_magnifier(self) -> int | None:
        """Return the Magnifier window to capture, or None after falling back."""
        if self._magnifier is None:
            from capture.backends.windows_magnifier_host import MagnifierCaptureHost

            host = MagnifierCaptureHost(
                lambda: _capture_monitor_rect(self.config.monitor_index),
                self.config.excluded_window_handles_provider,
                self._magnifier_failed,
            )
            try:
                host.start()
            except Exception as exc:  # noqa: BLE001 - keep capturing with global exclusion
                self._magnifier_wanted = False
                self._apply_global_window_exclusion(f"Windows Magnifier capture failed: {exc}")
                return None
            self._magnifier = host
            self._set_magnifier_active(True)
            print("[WindowCapture] Capturing the monitor through the Windows Magnifier", flush=True)
        return self._magnifier.hwnd

    def _stop_magnifier(self) -> None:
        host, self._magnifier = self._magnifier, None
        if host is not None:
            self._set_magnifier_active(False)
            host.stop()

    def _magnifier_failed(self, reason: str) -> None:
        """Hide the output globally and reopen an ordinary monitor session."""
        if not self._magnifier_wanted:
            return
        self._magnifier_wanted = False
        self._restart_session = True
        self._set_magnifier_active(False)
        self._apply_global_window_exclusion(f"Windows Magnifier capture failed: {reason}")
        stop = getattr(self._session, "stop", None)
        if callable(stop):
            stop()

    def _accept_software_paced_frame(self, now: float) -> bool:
        if not _software_throttle_enabled(self.capture_tool):
            return True
        try:
            provider = getattr(self.config, "fps_provider", None)
            fps = int(provider() if provider is not None else self.config.fps)
        except (TypeError, ValueError):
            return True
        if fps <= 0:
            return True

        interval = 1.0 / float(fps)
        if fps != self._software_pacing_fps:
            self._software_pacing_fps = fps
            self._software_frame_due = 0.0
        if self._software_frame_due <= 0.0:
            self._software_frame_due = now + interval
            return True

        # Callback arrival includes GPU interop and thread scheduling jitter.
        # Accept a small early arrival without advancing the long-term rate.
        tolerance = min(0.003, interval * 0.2)
        if now < self._software_frame_due - tolerance:
            self._software_limited_frames += 1
            return False

        if now - self._software_frame_due > interval:
            self._software_frame_due = now + interval
        else:
            self._software_frame_due += interval
        return True

    def _target_fps(self) -> int:
        try:
            provider = getattr(self.config, "fps_provider", None)
            return max(1, int(provider() if provider is not None else self.config.fps))
        except (TypeError, ValueError):
            return max(1, int(self.config.fps or 60))

    def _remember_emitted_frame(self, captured_frame, now: float) -> None:
        with self._replay_lock:
            self._replay_frame = captured_frame
            self._last_capture_ts = float(now)
            self._last_frame_emit_ts = float(now)

    def _next_capture_frame_id(self) -> int:
        with self._replay_lock:
            self._capture_frame_id += 1
            return self._capture_frame_id

    def _publish_captured_frame(self, captured_frame, now: float, on_frame) -> None:
        with self._frame_publish_lock:
            self._remember_emitted_frame(captured_frame, now)
            on_frame(captured_frame)

    def _replay_frame_if_due(self, now: float):
        with self._replay_lock:
            captured_frame = self._replay_frame
            if captured_frame is None:
                return None
            interval = 1.0 / float(self._target_fps())
            minimum_capture_stall = interval * (
                2.0 if self.capture_tool in {"WindowsCaptureCUDA", "WindowsCaptureROCm"} else 1.0
            )
            if float(now) - self._last_capture_ts + 1e-9 < minimum_capture_stall:
                return None
            if float(now) - self._last_frame_emit_ts + 1e-9 < interval:
                return None
            self._last_frame_emit_ts = float(now)
            metadata = dict(captured_frame.metadata)
            metadata["replayed_static_frame"] = True
            return replace(captured_frame, timestamp=float(now), metadata=metadata)

    def _publish_replay_frame_if_due(self, on_frame) -> None:
        with self._frame_publish_lock:
            replay_frame = self._replay_frame_if_due(time.perf_counter())
            if replay_frame is not None:
                on_frame(replay_frame)

    def _start_static_replay_worker(
        self,
        *,
        shutdown_event,
        on_frame,
        is_paused=None,
        is_hard_idle=None,
    ) -> None:
        def replay_worker():
            while not shutdown_event.is_set():
                interval = 1.0 / float(self._target_fps())
                if shutdown_event.wait(min(0.02, max(0.001, interval * 0.25))):
                    break
                if (is_hard_idle is not None and is_hard_idle()) or (
                    is_paused is not None and is_paused()
                ):
                    continue
                if self._frame_publish_lock is None:
                    replay_frame = self._replay_frame_if_due(time.perf_counter())
                    if replay_frame is not None:
                        on_frame(replay_frame)
                else:
                    self._publish_replay_frame_if_due(on_frame)

        self._replay_thread = threading.Thread(
            target=replay_worker,
            name="CaptureStaticReplay",
            daemon=True,
        )
        self._replay_thread.start()

    def _log_capture_fps(self, now: float) -> None:
        if self.capture_tool != "WindowsCaptureCUDA":
            return
        if not _env_bool("D2S_WGC_CAPTURE_FPS_LOG"):
            return
        if self._fps_last_log <= 0.0:
            self._fps_last_log = now
            self._fps_frames = 0
            return
        self._fps_frames += 1
        elapsed = now - self._fps_last_log
        if elapsed < 1.0:
            return
        fps = self._fps_frames / elapsed
        copy_ms = self._fps_copy_seconds * 1000.0 / max(self._fps_frames, 1)
        enqueue_ms = self._fps_enqueue_seconds * 1000.0 / max(self._fps_frames, 1)
        handler_ms = self._fps_handler_seconds * 1000.0 / max(self._fps_frames, 1)
        print(
            f"[WindowsCaptureCUDA] capture_fps={fps:.1f} frames={self._fps_frames} "
            f"monitor={self.config.monitor_index} mode={self.config.capture_mode} "
            f"copy_ms={copy_ms:.2f} enqueue_ms={enqueue_ms:.2f} handler_ms={handler_ms:.2f} "
            f"software_limited={self._software_limited_frames}",
            flush=True,
        )
        self._fps_last_log = now
        self._fps_frames = 0
        self._fps_copy_seconds = 0.0
        self._fps_enqueue_seconds = 0.0
        self._fps_handler_seconds = 0.0
        self._software_limited_frames = 0

    def _record_capture_timing(self, *, copy_seconds: float, enqueue_seconds: float, handler_seconds: float) -> None:
        if self.capture_tool != "WindowsCaptureCUDA":
            return
        if not _env_bool("D2S_WGC_CAPTURE_FPS_LOG"):
            return
        self._fps_copy_seconds += copy_seconds
        self._fps_enqueue_seconds += enqueue_seconds
        self._fps_handler_seconds += handler_seconds

    def _log_capture_gap(self, now: float, capture_kwargs: dict) -> None:
        if self.capture_tool != "WindowsCaptureCUDA":
            self._last_frame_ts = now
            return
        gap = now - self._last_frame_ts if self._last_frame_ts > 0.0 else 0.0
        self._last_frame_ts = now
        if not _env_bool("D2S_WGC_CAPTURE_GAP_LOG"):
            return
        if gap < 0.5:
            return
        if self._capture_gap_logs >= CAPTURE_GAP_LOG_LIMIT:
            return
        self._capture_gap_logs += 1
        line = (
            f"[CaptureGap] tool={self.capture_tool} mode={self.config.capture_mode} "
            f"monitor={self.config.monitor_index} gap={gap:.2f}s kwargs={capture_kwargs}"
        )
        if not _defer_capture_gap_log(line):
            _emit_capture_gap_log(line)

    def _start_keyboard_worker(self, shutdown_event):
        user32 = ctypes.windll.user32
        user32.ShowCursor.argtypes = [wintypes.BOOL]
        user32.ShowCursor.restype = ctypes.c_int
        user32.keybd_event.argtypes = [ctypes.c_ubyte, ctypes.c_ubyte, wintypes.DWORD, ctypes.c_ulonglong]
        user32.keybd_event.restype = None

        vk_menu = 0x12
        vk_tab = 0x09
        keyeventf_keyup = 0x0002

        def simulate_alt_tab():
            user32.keybd_event(vk_menu, 0, 0, 0)
            user32.keybd_event(vk_tab, 0, 0, 0)
            time.sleep(0.01)
            user32.keybd_event(vk_tab, 0, keyeventf_keyup, 0)
            user32.keybd_event(vk_menu, 0, keyeventf_keyup, 0)
            return True

        def keyboard_worker():
            while not shutdown_event.is_set():
                triggered = self._capture_started_event.wait(timeout=0.1)
                if shutdown_event.is_set():
                    break
                if not triggered:
                    continue
                try:
                    simulate_alt_tab()
                    time.sleep(0.2)
                    simulate_alt_tab()
                    if CAPTURE_CURSOR_DELAY_S:
                        time.sleep(CAPTURE_CURSOR_DELAY_S)
                except Exception as exc:
                    print(f"[keyboard] Exception during action: {exc}")
                finally:
                    break

        self._keyboard_thread = threading.Thread(target=keyboard_worker, name="CursorWorker", daemon=True)
        self._keyboard_thread.start()

    def run(
        self,
        *,
        shutdown_event,
        on_frame,
        on_error=None,
        on_closed=None,
        is_paused=None,
        is_hard_idle=None,
        on_paused=None,
        on_session_update=None,
        on_tick=None,
    ):
        if self.capture_tool in {"WindowsCaptureCUDA", "WindowsCaptureROCm"}:
            device_id = int(getattr(self.config, "device_id", 0) or 0)
            self._capture_adapter_luid, identity_error = _capture_adapter_luid(
                self.capture_tool, device_id
            )
            if not self._capture_adapter_luid:
                if self.config.gpu_required:
                    raise RuntimeError(
                        f"{self.capture_tool} GPU capture cannot verify adapter identity: "
                        f"{identity_error}"
                    )
                requested_tool = self.capture_tool
                self.capture_tool = "WindowsCapture"
                self.config = replace(self.config, capture_tool=self.capture_tool)
                print(
                    f"[{requested_tool}] adapter identity is unknown; "
                    f"using compatibility capture ({identity_error})",
                    flush=True,
                )
            else:
                print(
                    f"[{self.capture_tool}] device={device_id} "
                    f"capture_adapter_luid=0x{self._capture_adapter_luid:016x}",
                    flush=True,
                )
        _setup_dpi_awareness()
        if self.config.capture_mode == "Monitor":
            self._capture_monitor_rect = _capture_monitor_rect(
                self.config.monitor_index
            )
        WindowsCapture, Frame, InternalCaptureControl = _load_windows_capture(self.capture_tool)
        self._start_keyboard_worker(shutdown_event)
        # A CUDA replay would enqueue the same depth inference again. The
        # viewer and OpenXR presenter retain their latest completed image.
        if self.capture_tool != "WindowsCaptureCUDA":
            self._start_static_replay_worker(
                shutdown_event=shutdown_event,
                on_frame=on_frame,
                is_paused=is_paused,
                is_hard_idle=is_hard_idle,
            )
        on_closed_callback = on_closed
        # The provider is set only for same-monitor Local Viewer, where the
        # capture outline would be drawn around the stereo output.
        if callable(getattr(self.config, "excluded_window_handles_provider", None)):
            os.environ["D2S_WGC_HIDE_BORDER"] = "1"
        if _env_bool("D2S_FORCE_MAGNIFIER_CAPTURE") and self._magnifier_eligible():
            self._window_exclusion_disabled = True
            self._magnifier_wanted = True

        while not shutdown_event.is_set():
            if on_tick is not None:
                on_tick()
            if is_hard_idle is not None and is_hard_idle():
                if on_paused is not None:
                    on_paused("hard_idle")
                time.sleep(0.1)
                continue

            self._restart_session = False
            if not self._magnifier_wanted:
                self._stop_magnifier()
            capture_kwargs = _windows_capture_kwargs(
                self.config,
                self.capture_tool,
                include_window_exclusion=not self._window_exclusion_disabled,
            )
            exclusion_requested = "excluded_window_handles" in capture_kwargs
            initial_excluded_window_handles = tuple(
                int(hwnd)
                for hwnd in capture_kwargs.get("excluded_window_handles", ())
            )
            if exclusion_requested and not initial_excluded_window_handles:
                # An empty exclusion list still opens a WGC session and reports
                # a configuration iteration, but excludes nothing. That silently
                # restores the same-monitor feedback loop, so treat it as an
                # unavailable session exclusion and use global exclusion.
                capture_kwargs.pop("excluded_window_handles", None)
                exclusion_requested = False
                self._fallback_window_exclusion(
                    "no output window handles were registered before the capture session",
                    allow_magnifier=False,
                )
            if exclusion_requested and not callable(
                getattr(WindowsCapture, "set_excluded_windows", None)
            ):
                capture_kwargs.pop("excluded_window_handles", None)
                exclusion_requested = False
                self._fallback_window_exclusion(
                    "the installed GPU capture binding has no session-exclusion method"
                )
            if self._magnifier_wanted:
                magnifier_hwnd = self._start_magnifier()
                capture_kwargs.pop("excluded_window_handles", None)
                exclusion_requested = False
                initial_excluded_window_handles = ()
                if magnifier_hwnd is not None:
                    # The monitor index stays: it names the card to capture on.
                    capture_kwargs["window_hwnd"] = magnifier_hwnd
                    # The host already redraws at most once per refresh, and unevenly:
                    # any longer interval makes WGC drop the redraws that land early.
                    capture_kwargs["minimum_update_interval"] = 1
            if self.config.capture_mode != "Window":
                if os.environ.get('D2S_DEBUG', '0') in ('1', 'true', 'yes', 'on'):
                    print(
                        f"[capture_loop] WindowsCapture monitor_index={self.config.monitor_index} "
                        f"tool={self.capture_tool} kwargs={capture_kwargs}",
                        flush=True,
                    )
            if initial_excluded_window_handles:
                print(
                    "[WindowCapture] Starting WGC with initial output-window exclusions "
                    f"{list(initial_excluded_window_handles)}",
                    flush=True,
                )
            cap, cursor_capture_enabled = _create_windows_capture(
                WindowsCapture, capture_kwargs
            )
            if exclusion_requested and not bool(
                getattr(cap, "window_exclusion_available", False)
            ):
                self._fallback_window_exclusion(
                    "the installed GPU capture extension has no session-exclusion support"
                )
                if self._magnifier_wanted:
                    continue
            active_cap = cap
            active_exclusion_requested = exclusion_requested
            active_initial_excluded_window_handles = initial_excluded_window_handles
            active_capture_kwargs = capture_kwargs
            self._session = cap
            self._control = None
            self._software_frame_due = 0.0
            self._software_pacing_fps = 0
            self._software_limited_frames = 0
            if on_session_update is not None:
                on_session_update(self._session, self._control)

            window_exclusion_ready_sent = False

            @cap.event
            def on_frame_arrived(
                frame: Frame,
                internal_capture_control: InternalCaptureControl,
                _cap=active_cap,
                _exclusion_requested=active_exclusion_requested,
                _initial_excluded_window_handles=active_initial_excluded_window_handles,
                _capture_kwargs=active_capture_kwargs,
            ):
                nonlocal window_exclusion_ready_sent
                self._control = internal_capture_control
                if on_session_update is not None:
                    on_session_update(self._session, self._control)
                capture_start_time = time.perf_counter()
                if shutdown_event.is_set():
                    return
                if (is_hard_idle is not None and is_hard_idle()) or (is_paused is not None and is_paused()):
                    if on_paused is not None:
                        on_paused("paused")
                    return
                if not self._accept_software_paced_frame(capture_start_time):
                    return
                configuration_iteration = int(
                    getattr(frame, "configuration_iteration", 0) or 0
                )
                required_iteration = max(
                    int(
                        getattr(
                            _cap,
                            "_required_configuration_iteration",
                            0,
                        )
                        or 0
                    ),
                    int(
                        getattr(
                            _cap,
                            "window_exclusion_configuration_iteration",
                            0,
                        )
                        or 0
                    ),
                )
                if _exclusion_requested and required_iteration <= 0:
                    return
                if configuration_iteration < required_iteration:
                    return
                if "window_hwnd" in _capture_kwargs and not self._magnifier_confirmed:
                    if bool(frame.frame_buffer[::64, ::64, :3].any()):
                        self._magnifier_confirmed = True
                    else:
                        self._magnifier_black_frames += 1
                        if self._magnifier_black_frames >= MAGNIFIER_BLACK_FRAME_LIMIT:
                            self._magnifier_failed("the captured frames are black")
                        return
                if (
                    _exclusion_requested
                    and not window_exclusion_ready_sent
                    and required_iteration > 0
                ):
                    ready_callback = getattr(
                        self.config, "on_window_exclusion_ready", None
                    )
                    if callable(ready_callback):
                        ready_callback()
                    if _initial_excluded_window_handles:
                        print(
                            "[WindowCapture] Initial WGC exclusions active for output windows "
                            f"{list(_initial_excluded_window_handles)} at configuration "
                            f"{required_iteration} (frame {configuration_iteration})",
                            flush=True,
                        )
                    window_exclusion_ready_sent = True
                capture_frame_id = self._next_capture_frame_id()
                self._log_capture_gap(capture_start_time, _capture_kwargs)
                self._log_capture_fps(capture_start_time)
                copy_start_time = time.perf_counter()
                native_resource = _borrow_native_resource(frame.frame_buffer)
                if _env_bool("D2S_WGC_NATIVE_RESOURCE_REQUIRED") and native_resource is None:
                    raise RuntimeError(
                        "WindowsCapture did not expose a D3D11 resource while "
                        "D2S_WGC_NATIVE_RESOURCE_REQUIRED is enabled"
                    )
                raw, copy_mode, frame_raw_device = _copy_frame_buffer(
                    frame.frame_buffer,
                    self.capture_tool,
                    gpu_required=self.config.gpu_required,
                )
                if self.config.gpu_required and copy_mode is not FrameCopyMode.GPU_TENSOR:
                    raise RuntimeError(
                        f"{self.capture_tool} did not return a GPU tensor"
                    )
                enqueue_start_time = time.perf_counter()
                if native_resource is not None:
                    resource_contract = native_resource_contract(native_resource)
                else:
                    gpu_tensor = copy_mode is FrameCopyMode.GPU_TENSOR
                    resource_contract = {
                        "resource_kind": (
                            f"{frame_raw_device}_tensor" if gpu_tensor else "cpu_frame_buffer"
                        ),
                        "resource_format": type(frame.frame_buffer).__name__,
                        "resource_width": None,
                        "resource_height": None,
                        "adapter_luid": 0,
                        "adapter_identity": None,
                        "resource_lifecycle": (
                            "retained_tensor_reference" if gpu_tensor else "owned_copy"
                        ),
                    }
                native_output = native_resource is not None
                native_to_cpu = bool(native_output and raw is not native_resource)
                output_frame = native_resource if native_output else raw
                output_copy_mode = FrameCopyMode.NONE if native_output else copy_mode
                output_device = "d3d11" if native_output else frame_raw_device
                captured_frame = capture_frame_from_raw(
                    output_frame,
                    self.config.output_resolution,
                    capture_start_time,
                    config=self.config,
                    copy_mode=output_copy_mode,
                    original_format=(
                        str(resource_contract.get("resource_format"))
                        if native_output else type(frame.frame_buffer).__name__
                    ),
                    frame_raw_device=output_device,
                    native_resource=native_resource,
                    cpu_compat_frame=raw if native_to_cpu else None,
                    metadata={
                        "backend": "windows_capture_event",
                        "capture_frame_id": capture_frame_id,
                        "capture_configuration_iteration": configuration_iteration,
                        "cursor_capture": cursor_capture_enabled,
                        "cursor_position_uv": _cursor_position_uv(
                            self._capture_monitor_rect
                        ),
                        "capture_adapter_luid": self._capture_adapter_luid or None,
                        "capture_device_id": (
                            int(getattr(self.config, "device_id", 0) or 0)
                            if self._capture_adapter_luid else None
                        ),
                        "native_resource_output": native_output,
                        "capture_gpu": bool(
                            copy_mode is FrameCopyMode.GPU_TENSOR
                            or native_output
                        ),
                        **resource_contract,
                        "gpu_to_cpu": native_to_cpu,
                        "gpu_copy_count": 1 if native_to_cpu else 0,
                        "compatibility_copy_mode": (
                            copy_mode.value if native_to_cpu else None
                        ),
                        "compatibility_frame_retained": bool(native_to_cpu),
                        "zero_copy": bool(
                            copy_mode is FrameCopyMode.GPU_TENSOR
                            and not native_output
                        ),
                        # A direct WGC GPU tensor needs no host readback; the
                        # native-resource path remains unverified (zero-copy
                        # false) until a downstream consumer contract checks it.
                        "zero_copy_ready": bool(
                            copy_mode is FrameCopyMode.GPU_TENSOR
                            and not native_output
                        ),
                        "fallback_reason": (
                            "WGC native resource retained as primary frame; "
                            "CPU compatibility copy is available"
                            if native_to_cpu else None
                        ),
                    },
                )
                if self._frame_publish_lock is None:
                    self._remember_emitted_frame(captured_frame, capture_start_time)
                    on_frame(captured_frame)
                else:
                    self._publish_captured_frame(
                        captured_frame, capture_start_time, on_frame
                    )
                handler_end_time = time.perf_counter()
                self._record_capture_timing(
                    copy_seconds=enqueue_start_time - copy_start_time,
                    enqueue_seconds=handler_end_time - enqueue_start_time,
                    handler_seconds=handler_end_time - capture_start_time,
                )

            session_closed = False

            @cap.event
            def on_closed():
                # Reported after start() returns: a session that the OS rejects
                # closes before it raises, and is retried rather than reported.
                nonlocal session_closed
                session_closed = True

            try:
                start_free_threaded = getattr(cap, "start_free_threaded", None)
                if self.capture_tool == "WindowsCapture" and callable(start_free_threaded):
                    # The bundled blocking WGC loop retains the GIL between
                    # callbacks, starving inference and OpenXR presentation.
                    control = start_free_threaded()
                    try:
                        while not control.is_finished():
                            if shutdown_event.wait(0.01):
                                break
                            if is_hard_idle is not None and is_hard_idle():
                                break
                            if on_tick is not None:
                                on_tick()
                    finally:
                        if control.is_finished():
                            control.wait()
                        else:
                            control.stop()
                else:
                    cap.start()
            except Exception as exc:
                if exclusion_requested and "window exclusion" in str(exc).casefold():
                    # Windows without the WGC exclusion API. Reopen without the
                    # list; the output windows are excluded globally instead.
                    self._fallback_window_exclusion(str(exc))
                    continue
                if self._restart_session:
                    continue
                if session_closed and on_closed_callback is not None:
                    on_closed_callback()
                if on_error is not None:
                    on_error(exc)
                else:
                    self._stop_magnifier()
                    raise
                time.sleep(0.5)
            else:
                # Closing the session to leave the Magnifier is not a lost source.
                if session_closed and on_closed_callback is not None and not self._restart_session:
                    on_closed_callback()
            finally:
                self._control = None
                self._session = None
                if on_session_update is not None:
                    on_session_update(None, None)

            if shutdown_event.is_set():
                break
            time.sleep(0.1)

        self._stop_magnifier()

        if self._replay_thread is not None:
            self._replay_thread.join(timeout=0.2)
