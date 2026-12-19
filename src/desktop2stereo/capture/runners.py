from __future__ import annotations

import time
import threading
from dataclasses import replace
from typing import Callable

from .types import CaptureConfig, FrameCopyMode, capture_frame_from_raw


def _gpu_tensor_resource_kind(frame_device: str) -> str | None:
    prefix = str(frame_device or "").split(":", 1)[0].strip()
    if not prefix:
        return None
    if prefix == "cuda":
        try:
            import torch

            if getattr(getattr(torch, "version", None), "hip", None) is not None:
                return "rocm_tensor"
        except Exception:
            pass
        return "cuda_tensor"
    return f"{prefix}_tensor"


class PollingCaptureRunner:
    def __init__(self, config: CaptureConfig, source_factory: Callable[[], object]):
        self.config = config
        self._source_factory = source_factory
        self._source = None
        self._source_stopped = False
        self._control_stop = None
        self._control_thread = None
        self._frame_id = 0

    def _target_fps(self) -> int:
        provider = self.config.fps_provider
        if callable(provider):
            try:
                return max(1, min(240, int(provider())))
            except (TypeError, ValueError, RuntimeError):
                pass
        return max(1, min(240, int(self.config.fps)))

    @property
    def source(self):
        return self._source

    @property
    def playback_fps(self) -> float:
        return float(getattr(self._source, "_playback_fps", 0.0) or 0.0)

    def stop(self):
        control_stop = self._control_stop
        if control_stop is not None:
            control_stop.set()
        control_thread = self._control_thread
        if control_thread is not None and control_thread is not threading.current_thread():
            control_thread.join()
        if self._source is None or self._source_stopped:
            return
        stop = getattr(self._source, "stop", None)
        if callable(stop):
            stop()
        self._source_stopped = True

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
        self._source = None
        self._source_stopped = False
        session_announced = False
        control_stop = threading.Event()
        self._control_stop = control_stop
        control_thread = None
        try:
            self._source = self._source_factory()
            poll_control = getattr(self._source, "poll_control", None)
            if callable(poll_control) and str(getattr(self._source, "mode", "")).casefold() in {"video", "image"}:
                def poll_media_controls():
                    # Media FIFO can block on_frame while paused. Commands
                    # must still be serviced without discarding queued pixels.
                    while not control_stop.wait(0.005) and not shutdown_event.is_set():
                        try:
                            poll_control()
                        except Exception as exc:
                            if on_error is not None:
                                on_error(exc)
                            control_stop.set()
                control_thread = threading.Thread(target=poll_media_controls, name="MediaControls", daemon=True)
                self._control_thread = control_thread
                control_thread.start()
            if on_session_update is not None:
                session_announced = True
                # Expose the runner as the control object so the runtime
                # coordinator can stop both the source and its media-control
                # worker during shutdown.
                on_session_update(self._source, self)
            while not shutdown_event.is_set():
                try:
                    if on_tick is not None:
                        on_tick()
                    if is_hard_idle is not None and is_hard_idle():
                        poll_control = getattr(self._source, "poll_control", None)
                        if callable(poll_control):
                            poll_control()
                        if on_paused is not None:
                            on_paused("hard_idle")
                        time.sleep(0.1)
                        continue
                    if is_paused is not None and is_paused():
                        poll_control = getattr(self._source, "poll_control", None)
                        if callable(poll_control):
                            poll_control()
                        if on_paused is not None:
                            on_paused("paused")
                        time.sleep(0.05)
                        continue

                    capture_start_time = time.perf_counter()
                    native_grab = getattr(self._source, "grab_native_zero_copy", None)
                    if callable(native_grab):
                        # Native-only sources must wait and take under one
                        # producer lock; separate grab/take calls can miss a
                        # callback edge and halve the effective frame rate.
                        zero_copy, size = native_grab(
                            timeout=1.0 / self._target_fps()
                        )
                        frame_raw = None
                    else:
                        frame_raw, size = self._source.grab()
                        zero_copy = None
                    native_depth_profile = None
                    pop_native_depth = getattr(
                        self._source, "pop_native_depth_profile", None
                    )
                    if callable(pop_native_depth):
                        native_depth_profile = pop_native_depth()
                    if native_grab is None:
                        take_zero_copy = getattr(self._source, "take_latest_zero_copy", None)
                        if callable(take_zero_copy):
                            zero_copy = take_zero_copy()
                    if shutdown_event.is_set():
                        break
                    # Native-only ScreenCaptureKit intentionally has no CPU
                    # frame. Do not publish an empty poll between IOSurface
                    # callbacks; the next callback owns the real frame.
                    if frame_raw is None and zero_copy is None:
                        continue
                    frame_device = str(getattr(frame_raw, "device", ""))
                    gpu_frame = frame_device.split(":", 1)[0] in {"cuda", "mps", "xpu", "hip"}
                    zero_copy_ready = zero_copy is not None or gpu_frame
                    frame_config = self.config
                    source_mode = str(getattr(self._source, "mode", "")).casefold()
                    if source_mode in {"video", "image"}:
                        frame_config = replace(
                            self.config, capture_mode=source_mode.title()
                        )
                    source_frame_identity = getattr(
                        self._source, "current_source_frame_identity", None
                    )
                    source_generation = None
                    source_frame_index = None
                    source_pts = None
                    if (
                        isinstance(source_frame_identity, (tuple, list))
                        and len(source_frame_identity) >= 3
                    ):
                        source_generation = source_frame_identity[0]
                        source_frame_index = source_frame_identity[1]
                        source_pts = source_frame_identity[2]
                    on_frame(
                        capture_frame_from_raw(
                            frame_raw,
                            size,
                            capture_start_time,
                            config=frame_config,
                            copy_mode=(
                                FrameCopyMode.NONE if zero_copy_ready else FrameCopyMode.COPY
                            ),
                            original_format=str(getattr(self._source, "frame_format", "") or ""),
                            capture_size=(
                                (int(size[0]), int(size[1]))
                                if isinstance(size, (tuple, list)) and len(size) >= 2
                                else None
                            ),
                            sck_zero_copy=zero_copy,
                            metadata={
                                "backend": type(self._source).__name__,
                                "gpu_required": bool(self.config.gpu_required),
                                "capture_poll_started_at": capture_start_time,
                                "capture_poll_returned_at": time.perf_counter(),
                                "sck_callback_time": getattr(
                                    zero_copy, "callback_time", None
                                ),
                                "sck_presentation_time": getattr(
                                    zero_copy, "presentation_time", None
                                ),
                                "capture_frame_status": getattr(
                                    zero_copy, "frame_status", None
                                ),
                                "zero_copy": zero_copy_ready,
                                "zero_copy_ready": zero_copy_ready,
                                "gpu_to_cpu": False if zero_copy_ready else None,
                                "gpu_copy_count": 0 if zero_copy_ready else None,
                                "resource_kind": (
                                    str(
                                        getattr(zero_copy, "resource_kind", "iosurface_metal")
                                    ) if zero_copy is not None
                                    else _gpu_tensor_resource_kind(frame_device) if gpu_frame
                                    else None
                                ),
                                "resource_format": (
                                    str(
                                        getattr(zero_copy, "resource_format", "BGRA8Unorm")
                                    ) if zero_copy is not None
                                    else str(getattr(self._source, "frame_format", "") or "RGBP") if gpu_frame
                                    else None
                                ),
                                "capture_frame_id": self._frame_id,
                                "media_generation": (
                                    source_generation
                                    if source_generation is not None
                                    else getattr(self._source, "media_generation", None)
                                ),
                                "source_frame_index": source_frame_index,
                                "source_pts": source_pts,
                                "media_playback_fps": self.playback_fps or None,
                                **dict(getattr(self._source, "_current_source_metadata", None) or {}),
                                "media_source_fps": float(getattr(self._source, "_source_fps", 0.0) or 0.0) or None,
                                **({
                                    "native_depth_profile": native_depth_profile,
                                    "native_depth_backend": "openvino_d3d11_remote",
                                } if native_depth_profile is not None else {}),
                            },
                        )
                    )
                    self._frame_id += 1
                except Exception as exc:
                    if on_error is not None:
                        on_error(exc)
                    else:
                        raise
        finally:
            control_stop.set()
            if control_thread is not None:
                control_thread.join()
            self._control_thread = None
            try:
                self.stop()
            finally:
                self._control_stop = None
                try:
                    if on_session_update is not None and session_announced:
                        on_session_update(None, None)
                finally:
                    if on_closed is not None:
                        on_closed()
