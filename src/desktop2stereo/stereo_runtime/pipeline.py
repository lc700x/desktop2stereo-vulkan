from __future__ import annotations

import json
import math
import os
import platform
import queue
import time
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from dataclasses import dataclass, is_dataclass, replace
from pathlib import Path

from capture.types import CapturedFrame, compatibility_frame

from .cadence_governor import StableCadenceGovernor
from .render_size import (
    RenderSizeConfig,
    resolve_processing_size,
    runtime_output_size_text,
)
from .settings_snapshot import (
    RuntimeSettingsPipelineRebuildRequired,
    RuntimeSettingsRestartRequired,
    RuntimeSettingsSnapshot,
)


@dataclass
class _ParallelDepthJob:
    frame_id: int
    future: object
    frame_rgb: object
    runtime_rgb: object
    frame_raw: object
    size: object
    capture_start_time: float
    captured_frame: object
    render_size: object
    process_latency: float
    source_target_changed: bool = False
    render_size_changed: bool = False


class _ParallelDepthScheduler:
    """Bounded depth-only workers; presentation remains on the caller thread."""

    def __init__(self, runtime, max_workers: int = 2):
        self.runtime = runtime
        self.worker_count = max(1, min(int(max_workers), 3))
        self.executor = ThreadPoolExecutor(max_workers=self.worker_count,
                                            thread_name_prefix="d2s-depth")
        self.next_frame_id = 0
        self.pending: list[_ParallelDepthJob] = []
        self.dropped = 0
        self.effective_limit = self.worker_count

    def can_submit(self) -> bool:
        return len(self.pending) < self.effective_limit

    def set_effective_limit(self, limit: int) -> bool:
        resolved = max(1, min(self.worker_count, int(limit)))
        if resolved == self.effective_limit:
            return False
        self.effective_limit = resolved
        self.trim(resolved)
        return True

    def submit(
        self,
        runtime_rgb,
        *,
        native_capture=None,
        capture_frame_id=None,
        **metadata,
    ) -> _ParallelDepthJob:
        frame_id = self.next_frame_id
        self.next_frame_id += 1
        if native_capture is None:
            future = self.executor.submit(
                self.runtime.predict_openxr_depth, runtime_rgb
            )
        else:
            future = self.executor.submit(
                self.runtime.predict_openxr_depth,
                runtime_rgb,
                native_capture=native_capture,
                capture_frame_id=capture_frame_id,
            )
        job = _ParallelDepthJob(frame_id=frame_id, future=future, runtime_rgb=runtime_rgb, **metadata)
        self.pending.append(job)
        return job

    def pop_ready(self, *, block: bool = False) -> _ParallelDepthJob | None:
        if not self.pending:
            return None
        job = self.pending[0]
        if not job.future.done() and not block:
            return None
        try:
            job.depth_profile = job.future.result()
        except Exception:
            self.pending.pop(0)
            raise
        self.pending.pop(0)
        return job

    def drain(self) -> None:
        """Finish and discard every job already queued."""
        while self.pop_ready(block=True) is not None:
            pass

    def trim(self, limit: int) -> None:
        limit = max(1, min(self.effective_limit, int(limit)))
        while len(self.pending) > limit:
            # Drop only work that has not started; cancelling a running CUDA
            # launch is unsafe and the bounded queue prevents accumulation.
            index = next((i for i, item in enumerate(self.pending) if not item.future.running()), None)
            if index is None:
                break
            job = self.pending.pop(index)
            if job.future.cancel():
                self.dropped += 1

    def close(self) -> None:
        # CoreML/MPS work owns native execution streams. The runtime must not
        # release its provider while a depth worker is still unwinding those
        # streams during interpreter shutdown.
        self.executor.shutdown(wait=True, cancel_futures=True)

_OPENXR_FULL_SYNTHESIS_PRESETS = {"cinema", "game_low_latency", "still_image_hq", "debug_export"}


def _env_flag(name: str) -> bool:
    return str(os.environ.get(name, "0") or "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _native_coreml_capture_enabled(ctx) -> bool:
    """Use native ScreenCaptureKit input when the runtime requires GPU frames."""
    if platform.system() != "Darwin":
        return False
    if bool(getattr(ctx, "gpu_required", False)):
        return True
    if ctx.run_mode in {"Local Viewer", "Viewer"}:
        return True
    return bool(
        getattr(ctx, "application_runtime_target", None) == "network_stream"
        and _env_flag("D2S_MAC_STREAM_NATIVE_IO")
    )


def _runtime_diag_stage() -> str:
    if _env_flag("D2S_RUNTIME_DROP_ONLY"):
        return "raw"
    return str(os.environ.get("D2S_RUNTIME_DIAG_STAGE", "full") or "full").strip().lower()


def _save_preprocess_image_diagnostic(
    frame_rgb,
    *,
    capture_size,
    render_size,
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Save the exact RGB image consumed by inference for one-shot comparison."""
    import cv2
    import numpy as np

    backend = str(getattr(frame_rgb, "_d2s_preprocess_backend", "unknown"))
    value = frame_rgb.detach() if hasattr(frame_rgb, "detach") else frame_rgb
    if getattr(value, "ndim", 0) == 4:
        value = value[0]
    if getattr(value, "ndim", 0) != 3:
        raise ValueError(
            "preprocess diagnostic requires a 3D RGB frame, "
            f"got {getattr(value, 'shape', None)}"
        )
    if int(value.shape[0]) in (3, 4):
        value = (
            value[:3].permute(1, 2, 0)
            if hasattr(value, "permute")
            else np.moveaxis(value[:3], 0, -1)
        )
    else:
        value = value[..., :3]
    if hasattr(value, "cpu"):
        value = value.cpu().numpy()
    image_rgb = np.asarray(value)
    if np.issubdtype(image_rgb.dtype, np.floating):
        image_rgb = np.rint(np.clip(image_rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    else:
        image_rgb = np.clip(image_rgb, 0, 255).astype(np.uint8)

    capture_width, capture_height = int(capture_size[0]), int(capture_size[1])
    render_width, render_height = int(render_size[0]), int(render_size[1])
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    stem = (
        f"preprocess_{capture_width}x{capture_height}_to_"
        f"{render_width}x{render_height}_{stamp}"
    )
    image_path = destination / f"{stem}.png"
    manifest_path = destination / f"{stem}.json"
    if not cv2.imwrite(str(image_path), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"failed to save preprocess diagnostic image: {image_path}")
    manifest_path.write_text(
        json.dumps(
            {
                "stage": "after_capture_preprocess_before_inference",
                "capture_size": [capture_width, capture_height],
                "render_size": [render_width, render_height],
                "image_size": [int(image_rgb.shape[1]), int(image_rgb.shape[0])],
                "preprocess_backend": backend,
                "image": image_path.name,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return image_path, manifest_path


def _rcas_reference(image_rgb, sharpness: float = 0.35):
    """Small CPU reference for comparing RCAS after area downsampling."""
    import numpy as np

    image = np.asarray(image_rgb, dtype=np.float32) * (1.0 / 255.0)
    padded = np.pad(image, ((1, 1), (1, 1), (0, 0)), mode="edge")
    center = padded[1:-1, 1:-1]
    up = padded[:-2, 1:-1]
    left = padded[1:-1, :-2]
    right = padded[1:-1, 2:]
    down = padded[2:, 1:-1]
    minimum = np.minimum(np.minimum(up, left), np.minimum(right, down))
    maximum = np.maximum(np.maximum(up, left), np.maximum(right, down))
    hit_min = minimum / np.maximum(4.0 * maximum, 1.0e-6)
    hit_max = (1.0 - maximum) / np.minimum(4.0 * minimum - 4.0, -1.0e-6)
    lobe = np.maximum(-hit_min, hit_max)
    lobe = np.maximum(-0.1875, np.minimum(lobe, 0.0))
    lobe *= 2.0 ** (-max(0.0, float(sharpness)))
    result = (lobe * (up + left + right + down) + center) / (4.0 * lobe + 1.0)
    return np.rint(np.clip(result, 0.0, 1.0) * 255.0).astype(np.uint8)


def _save_downsample_filter_comparison(
    frame_raw,
    *,
    capture_size,
    render_size,
    output_dir: str | Path,
) -> Path | None:
    """Export multiple downsample candidates from the same untouched raw frame."""
    import cv2
    import numpy as np

    capture_width, capture_height = int(capture_size[0]), int(capture_size[1])
    render_width, render_height = int(render_size[0]), int(render_size[1])
    if capture_width <= render_width or capture_height <= render_height:
        return None
    value = frame_raw.detach() if hasattr(frame_raw, "detach") else frame_raw
    if getattr(value, "ndim", 0) == 4:
        value = value[0]
    if hasattr(value, "cpu"):
        value = value.cpu().numpy()
    raw = np.asarray(value)
    if raw.ndim != 3 or raw.shape[-1] not in (3, 4):
        raise ValueError(f"downsample comparison requires HWC BGR/BGRA input, got {raw.shape}")
    source_rgb = cv2.cvtColor(
        raw,
        cv2.COLOR_BGRA2RGB if raw.shape[-1] == 4 else cv2.COLOR_BGR2RGB,
    )
    target = (render_width, render_height)
    area = cv2.resize(source_rgb, target, interpolation=cv2.INTER_AREA)
    lanczos4 = cv2.resize(source_rgb, target, interpolation=cv2.INTER_LANCZOS4)
    bicubic = cv2.resize(source_rgb, target, interpolation=cv2.INTER_CUBIC)
    area_rcas = _rcas_reference(area, 0.35)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    comparison_dir = Path(output_dir) / (
        f"downsample_compare_{capture_width}x{capture_height}_to_"
        f"{render_width}x{render_height}_{stamp}"
    )
    comparison_dir.mkdir(parents=True, exist_ok=True)
    images = {
        "00_source_rgb.png": source_rgb,
        "01_area.png": area,
        "02_lanczos4.png": lanczos4,
        "03_bicubic.png": bicubic,
        "04_area_rcas_035.png": area_rcas,
    }
    for name, image_rgb in images.items():
        path = comparison_dir / name
        if not cv2.imwrite(str(path), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)):
            raise RuntimeError(f"failed to save downsample comparison image: {path}")
    (comparison_dir / "manifest.json").write_text(
        json.dumps(
            {
                "stage": "same_raw_capture_downsample_comparison",
                "capture_size": [capture_width, capture_height],
                "render_size": [render_width, render_height],
                "candidates": list(images),
                "area_rcas_sharpness": 0.35,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return comparison_dir


@dataclass(frozen=True)
class RuntimePipelineContext:
    shutdown_event: object
    raw_q: object
    runtime_q: object
    time_sleep: float
    run_mode: str
    openxr_runtime_direct: bool
    stereo_active_preset: str | None
    device: object
    use_cudart: bool
    thread_latencies: dict
    stereo_runtime: object
    capture_frame_to_rgb: Callable
    prepare_rgb_for_stereo_runtime: Callable
    current_openxr_render_config: Callable[[], object]
    is_hard_idle: Callable[[], bool]
    is_source_paused: Callable[[], bool]
    log_source_health: Callable[[], None]
    source_stat_inc: Callable[..., None]
    breakdown_inc: Callable[..., None]
    breakdown_add_time: Callable[..., None]
    breakdown_add_runtime_timing: Callable[..., None]
    set_preprocess_backend: Callable[[str], None]
    queue_clear: Callable[[object], None]
    queue_drain_latest: Callable[[object, object], object]
    queue_put_latest: Callable[[object, object], None]
    log_stereo_runtime_mode_once: Callable[[], None]
    apply_stereo_hot_reload_if_needed: Callable[[], None]
    warmup_stereo_once_for_frame: Callable[[object], None]
    log_fast_plus_fused_runtime_state: Callable[[object], None]
    runtime_ready_event: object | None = None
    application_runtime_target: str | None = None
    output_transport: str | None = None
    settings_update_q: object | None = None
    render_size_config: RenderSizeConfig | None = None
    capture_size_hint: tuple[int, int] | None = None
    runtime_config: object | None = None
    openxr_presenter_pressure: Callable[[], bool] | None = None
    gpu_required: bool = False
    # Disable the legacy temporal depth cache for media. Exact future-frame
    # depth prefetch is handled by the bounded parallel scheduler below and is
    # never a borrowed previous-frame depth.
    media_depth_reuse_disabled: bool = False
    capture_mode: str | None = None
    # Output-screen bounds, or a callable returning them when they can change.
    render_size_limit: tuple[int, int] | Callable[[], tuple[int, int] | None] | None = None
    on_rocm_device_error: Callable[[Exception], bool] | None = None


class GPURequiredError(RuntimeError):
    """The active runtime could not preserve a GPU-resident image path."""


def _runtime_output_device(runtime_result):
    """Return the device of the first output image the runtime produced.

    ``StereoRuntimeResult`` presents a packed ``sbs`` frame, while
    ``OpenXRRuntimeResult`` presents ``left_eye``/``right_eye`` and has no
    ``sbs`` field at all, so the guard must probe every presentation surface.
    """
    for name in ("sbs", "left_eye", "right_eye", "source_rgb", "depth"):
        device = getattr(getattr(runtime_result, name, None), "device", None)
        if getattr(device, "type", None) is not None:
            return device
    return None


def _drain_latest_nowait(q: object | None):
    if q is None:
        return None
    latest = None
    while True:
        try:
            latest = q.get_nowait()
        except queue.Empty:
            return latest


def _openxr_full_synthesis_enabled(ctx: RuntimePipelineContext) -> bool:
    if ctx.run_mode != "OpenXR":
        return False
    if not ctx.openxr_runtime_direct:
        return True
    return str(ctx.stereo_active_preset or "").strip().lower() in _OPENXR_FULL_SYNTHESIS_PRESETS


def _openxr_realtime_synthesis_config(config):
    if config is None:
        return None
    updates = {}
    if bool(getattr(config, "temporal", False)):
        updates.update(temporal=False, temporal_strength=0.0, auto_reset_temporal=False)
    return replace(config, **updates) if updates and is_dataclass(config) else config


def _active_preset_for_snapshot(settings_snapshot, active_preset):
    snapshot_preset = getattr(settings_snapshot, "stereo_preset", None)
    if snapshot_preset == "auto":
        return active_preset
    return snapshot_preset or active_preset


def _apply_latest_settings_snapshot(ctx: RuntimePipelineContext):
    settings_snapshot = _drain_latest_nowait(ctx.settings_update_q)
    if settings_snapshot is None:
        return None
    change_class = ctx.stereo_runtime.apply_settings_snapshot(
        settings_snapshot,
        active_preset=_active_preset_for_snapshot(settings_snapshot, ctx.stereo_active_preset),
    )
    if settings_snapshot.on_applied is not None:
        settings_snapshot.on_applied()
    ctx.source_stat_inc(
        "settings_updates",
        last_settings_version=int(settings_snapshot.version),
        last_settings_change_class=change_class.value,
    )
    return change_class


def _captured_frame_uses_cuda_capture(captured_frame: CapturedFrame | None) -> bool:
    if str(getattr(captured_frame, "capture_tool", "") or "").strip().lower() != "windowscapturecuda":
        return False
    return str(getattr(captured_frame, "capture_mode", "") or "").strip().lower() in {"monitor", "window"}


def _enable_openxr_depth_cuda_graph_if_needed(
    ctx: RuntimePipelineContext,
    openxr_full_synthesis: bool,
    captured_frame: CapturedFrame | None = None,
) -> None:
    if not openxr_full_synthesis:
        return
    # A graph first enabled here would be captured after frame acquisition.
    # WindowsCaptureCUDA can use it safely when the provider prepared it before
    # capture startup; otherwise retain the existing enqueue fallback.
    if _captured_frame_uses_cuda_capture(captured_frame):
        config = getattr(ctx.stereo_runtime, "config", None)
        if config is not None and bool(getattr(config, "use_cuda_graph", False)):
            depth_provider = getattr(ctx.stereo_runtime, "depth_provider", None)
            depth_provider = getattr(depth_provider, "_provider", depth_provider)
            if bool(getattr(depth_provider, "_cuda_graph_prepared", False)):
                ctx.source_stat_inc("openxr_depth_cuda_graph_preserved_cuda_capture")
                return
            # WindowsCaptureCUDA owns a blocking capture stream. Rebuilding the
            # provider avoids capturing a graph after frame acquisition begins.
            ctx.stereo_runtime.apply_settings_snapshot(
                RuntimeSettingsSnapshot(version=int(time.time() * 1000), timestamp=time.time(), use_cuda_graph=False),
                active_preset=ctx.stereo_active_preset,
            )
            ctx.source_stat_inc("openxr_depth_cuda_graph_disabled_cuda_capture")
        ctx.source_stat_inc("openxr_depth_cuda_graph_skipped_cuda_capture")


def _prewarm_gpu_runtime_before_capture(ctx, render_config: RenderSizeConfig | None) -> None:
    capture_hint = getattr(ctx, "capture_size_hint", None)
    device = getattr(ctx, "device", None)
    runtime = getattr(ctx, "stereo_runtime", None)
    if capture_hint is None or device is None or runtime is None:
        return
    try:
        import torch

        device = torch.device(device)
        if device.type != "cuda" or not torch.cuda.is_available():
            return
        width, height = _resolve_pipeline_render_size(
            capture_hint,
            render_config,
            getattr(ctx, "render_size_limit", None),
        )
        if width <= 0 or height <= 0:
            return
        rgb = torch.zeros((1, 3, height, width), device=device, dtype=torch.float32)
        depth_warmup = getattr(runtime, "_predict_depth_profile", None)
        if callable(depth_warmup):
            with torch.inference_mode():
                depth_warmup(rgb)
            torch.cuda.synchronize(device)
        stereo_warmup = getattr(ctx, "warmup_stereo_once_for_frame", None)
        if callable(stereo_warmup):
            with torch.inference_mode():
                stereo_warmup(rgb)
            torch.cuda.synchronize(device)
        print(
            f"[RuntimePipeline] GPU inference and stereo warmup complete before capture: {width}x{height}",
            flush=True,
        )
    except Exception as exc:
        source_stat_inc = getattr(ctx, "source_stat_inc", None)
        if callable(source_stat_inc):
            source_stat_inc(
                "runtime_gpu_prewarm_failed",
                last_error=f"{type(exc).__name__}: {exc}",
            )
        print(
            f"[RuntimePipeline] GPU prewarm skipped: {type(exc).__name__}: {exc}",
            flush=True,
        )


def _unpack_raw_queue_item(item):
    if isinstance(item, CapturedFrame):
        # Resolve render policy from actual captured dimensions.  The legacy
        # target_height is only a requested preprocessing hint; using it here
        # loses source aspect ratio and can upscale a 1920x1200 capture to a
        # configured 4K height.
        source_size = None
        if isinstance(item.capture_size, (tuple, list)) and len(item.capture_size) >= 2:
            try:
                candidate = (int(item.capture_size[0]), int(item.capture_size[1]))
            except (TypeError, ValueError):
                candidate = None
            if candidate is not None and candidate[0] > 0 and candidate[1] > 0:
                source_size = candidate
        if source_size is None:
            frame = compatibility_frame(item)
            shape = tuple(getattr(frame, "shape", ()))
            if len(shape) == 4:
                source_size = (int(shape[3]), int(shape[2]))
            elif len(shape) >= 2:
                source_size = (int(shape[1]), int(shape[0]))
            else:
                source_size = item.target_height
        return compatibility_frame(item), source_size, item.timestamp, item
    frame_raw, size, capture_start_time = item
    shape = tuple(getattr(frame_raw, "shape", ()))
    if len(shape) == 4:
        size = (int(shape[3]), int(shape[2]))
    elif len(shape) >= 2:
        size = (int(shape[1]), int(shape[0]))
    return frame_raw, size, capture_start_time, None

def _runtime_depth_backend(runtime) -> str:
    try:
        report = runtime.provider_report()
    except Exception:
        report = {}
    backend = report.get("depth_backend") if isinstance(report, dict) else None
    if not backend:
        backend = getattr(getattr(runtime, "config", None), "depth_backend", "")
    return str(backend or "").strip().lower()


def _runtime_consumer_adapter_luid(runtime) -> int:
    candidates = (
        getattr(runtime, "_vulkan_stereo_backend", None),
        getattr(runtime, "_vulkan_context", None),
        getattr(getattr(runtime, "config", None), "adapter_luid", None),
    )
    for candidate in candidates:
        value = getattr(candidate, "adapter_luid", candidate)
        try:
            value = int(value or 0)
        except (TypeError, ValueError):
            value = 0
        if value:
            return value
    return 0


def _prepare_frame_input(ctx, captured_frame, frame_raw):
    if captured_frame is None or _runtime_depth_backend(ctx.stereo_runtime) != "directml":
        return frame_raw
    from .providers.directml_resource import prepare_directml_input

    prepared, decision = prepare_directml_input(
        captured_frame,
        consumer_adapter_luid=_runtime_consumer_adapter_luid(ctx.stereo_runtime),
        allow_cpu_fallback=True,
    )
    if decision is not None:
        captured_frame.metadata.update({
            "directml_resource_mode": decision.mode,
            "directml_resource_reason": decision.reason,
            "directml_consumer_adapter_luid": decision.consumer_adapter_luid,
            "directml_gpu_to_cpu": decision.gpu_to_cpu,
            "directml_gpu_copy_count": decision.gpu_copy_count,
            "directml_zero_copy_ready": decision.zero_copy_ready,
            "directml_fallback_reason": (
                decision.reason if decision.mode == "cpu_compat" else None
            ),
        })
    return prepared


def _resolve_pipeline_render_size(
    size,
    config: RenderSizeConfig | None,
    render_size_limit: tuple[int, int] | Callable[[], tuple[int, int] | None] | None = None,
):
    if isinstance(size, (tuple, list)) and len(size) == 2:
        return resolve_processing_size(size, config, render_size_limit)
    return size


def _reset_runtime_temporal_state(runtime) -> None:
    temporal_state = getattr(runtime, "temporal_state", None)
    reset_stereo = getattr(temporal_state, "reset_stereo", None)
    if callable(reset_stereo):
        reset_stereo()


def _source_target_key(captured_frame: CapturedFrame | None):
    if captured_frame is None:
        return ("legacy",)
    metadata = captured_frame.metadata if isinstance(captured_frame.metadata, dict) else {}
    metadata_parts = tuple(
        (key, str(metadata[key]))
        for key in (
            "source_id",
            "source_key",
            "capture_source",
            "capture_target",
            "target_id",
            "media_generation",
            "window_handle",
            "hwnd",
        )
        if key in metadata and metadata[key] is not None
    )
    return (
        "captured",
        str(captured_frame.capture_mode or ""),
        int(captured_frame.monitor_index or 0),
        str(captured_frame.window_title or ""),
        metadata_parts,
    )


def _append_temporal_reset_reason(debug_info: dict, reason: str) -> None:
    current = debug_info.get("temporal_reset_reason")
    if not current:
        debug_info["temporal_reset_reason"] = reason
        return
    reasons = [part.strip() for part in str(current).split(",") if part.strip()]
    if reason not in reasons:
        reasons.append(reason)
    debug_info["temporal_reset_reason"] = ",".join(reasons)


def _rgb_size_text(frame) -> str:
    shape = tuple(getattr(frame, "shape", ()))
    if len(shape) == 4:
        return f"{int(shape[3])}x{int(shape[2])}"
    if len(shape) == 3 and shape[0] in (3, 4):
        return f"{int(shape[2])}x{int(shape[1])}"
    if len(shape) == 3:
        return f"{int(shape[1])}x{int(shape[0])}"
    return "unknown"


def _gpu_capture_input_requires_device_residency(ctx, captured_frame: CapturedFrame | None) -> bool:
    if not bool(getattr(ctx, "gpu_required", False)):
        return False
    capture_mode = str(getattr(captured_frame, "capture_mode", "") or "").strip().casefold()
    capture_tool = str(getattr(captured_frame, "capture_tool", "") or "").strip().casefold()
    if capture_tool == "desktopduplication":
        # Native DD returns a host BGRA frame by design. The normal pipeline
        # uploads it once through capture_frame_to_rgb(device=cuda) before any
        # GPU inference; rejecting it here prevents the only high-rate
        # non-WGC capture path on Windows from running.
        return False
    return capture_mode not in {"video", "image"}


def _capture_zero_copy(captured_frame: CapturedFrame | None):
    if captured_frame is None:
        return None
    if "zero_copy" in captured_frame.metadata:
        return bool(captured_frame.metadata["zero_copy"])
    return captured_frame.copy_mode.value == "none"


def _capture_copy_mode(captured_frame: CapturedFrame | None):
    if captured_frame is None:
        return None
    metadata = captured_frame.metadata if isinstance(captured_frame.metadata, dict) else {}
    if captured_frame.cpu_compat_frame is not None:
        return str(metadata.get("compatibility_copy_mode") or "cpu_compat")
    return captured_frame.copy_mode.value


def _capture_debug_fields(captured_frame: CapturedFrame | None, frame_rgb) -> dict:
    fields = {
        "preprocess_device_origin": getattr(frame_rgb, "_d2s_preprocess_device_origin", None),
        "preprocess_device_output": getattr(frame_rgb, "_d2s_preprocess_device_output", None),
        "preprocess_device_transfer": getattr(frame_rgb, "_d2s_preprocess_device_transfer", None),
        "preprocess_input_kind": getattr(frame_rgb, "_d2s_preprocess_input_kind", None),
        "capture_copy_mode": getattr(frame_rgb, "_d2s_capture_copy_mode", _capture_copy_mode(captured_frame)),
        "capture_zero_copy": getattr(frame_rgb, "_d2s_capture_zero_copy", _capture_zero_copy(captured_frame)),
    }
    if captured_frame is not None:
        metadata = captured_frame.metadata if isinstance(captured_frame.metadata, dict) else {}
        gpu_to_cpu = metadata.get("gpu_to_cpu")
        if gpu_to_cpu is None:
            gpu_to_cpu = metadata.get("directml_gpu_to_cpu")
        fields["raw_image_cpu_readbacks"] = (
            None if gpu_to_cpu is None else int(bool(gpu_to_cpu))
        )
        fields.update(
            capture_tool=captured_frame.capture_tool,
            capture_mode=captured_frame.capture_mode,
            capture_timestamp_source=metadata.get("capture_timestamp_source"),
            capture_frame_status=metadata.get("capture_frame_status"),
            capture_frame_raw_device=captured_frame.frame_raw_device,
            capture_frame_raw_type=captured_frame.frame_raw_type,
            capture_frame_raw_dtype=captured_frame.frame_raw_dtype,
            capture_size=captured_frame.capture_size or (
                (
                    metadata.get("resource_width"),
                    metadata.get("resource_height"),
                )
                if metadata.get("resource_width") is not None
                or metadata.get("resource_height") is not None
                else None
            ),
            capture_resource_kind=metadata.get("resource_kind"),
            capture_resource_format=metadata.get("resource_format"),
            capture_adapter_luid=metadata.get("adapter_luid"),
            capture_adapter_uuid=metadata.get("adapter_uuid"),
            capture_pci_bdf=metadata.get("pci_bdf"),
            capture_adapter_identity=metadata.get("adapter_identity"),
            capture_gpu_to_cpu=metadata.get("gpu_to_cpu"),
            capture_gpu_copy_count=metadata.get("gpu_copy_count"),
            capture_zero_copy_ready=metadata.get("zero_copy_ready"),
            capture_resource_lifecycle=metadata.get("resource_lifecycle"),
            capture_native_resource_output=metadata.get("native_resource_output"),
            capture_compatibility_frame_retained=metadata.get("compatibility_frame_retained"),
            capture_compatibility_copy_mode=metadata.get("compatibility_copy_mode"),
            directml_resource_mode=metadata.get("directml_resource_mode"),
            directml_resource_reason=metadata.get("directml_resource_reason"),
            directml_consumer_adapter_luid=metadata.get("directml_consumer_adapter_luid"),
            directml_gpu_to_cpu=metadata.get("directml_gpu_to_cpu"),
            directml_gpu_copy_count=metadata.get("directml_gpu_copy_count"),
            directml_zero_copy_ready=metadata.get("directml_zero_copy_ready"),
            directml_fallback_reason=metadata.get("directml_fallback_reason"),
            capture_fallback_reason=metadata.get("fallback_reason"),
        )
    return {key: value for key, value in fields.items() if value is not None}


def _attach_capture_debug(
    runtime_result,
    captured_frame: CapturedFrame | None,
    frame_rgb,
    *,
    depth_source_frame_id: int | None = None,
    depth_reused_cursor_only: bool = False,
) -> None:
    debug_info = getattr(runtime_result, "debug_info", None)
    if isinstance(debug_info, dict):
        debug_info.update(_capture_debug_fields(captured_frame, frame_rgb))
    if captured_frame is None:
        return
    metadata = captured_frame.metadata if isinstance(captured_frame.metadata, dict) else {}
    try:
        capture_timestamp = float(captured_frame.timestamp)
    except (TypeError, ValueError):
        capture_timestamp = None
    if capture_timestamp is not None:
        object.__setattr__(runtime_result, "capture_timestamp", capture_timestamp)
        if isinstance(debug_info, dict):
            debug_info["capture_to_runtime_ready_ms"] = max(
                0.0, (time.perf_counter() - capture_timestamp) * 1000.0
            )
    if isinstance(debug_info, dict):
        for key in ("sck_callback_time", "capture_poll_returned_at"):
            try:
                value = float(metadata[key])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(value):
                debug_info[key] = value
        debug_info["replayed_static_frame"] = int(bool(metadata.get("replayed_static_frame")))
    capture_frame_id = metadata.get("capture_frame_id")
    if capture_frame_id is None:
        return
    try:
        capture_frame_id = int(capture_frame_id)
    except (TypeError, ValueError):
        return
    depth_finite = bool(getattr(runtime_result, "depth_finite", True))
    try:
        depth_frame_id = int(
            capture_frame_id
            if depth_source_frame_id is None
            else depth_source_frame_id
        )
    except (TypeError, ValueError):
        depth_frame_id = capture_frame_id
    depth_complete = depth_finite and getattr(runtime_result, "depth", None) is not None
    depth_age_frames = max(0, capture_frame_id - depth_frame_id)
    object.__setattr__(runtime_result, "capture_frame_id", capture_frame_id)
    object.__setattr__(runtime_result, "depth_frame_id", depth_frame_id)
    object.__setattr__(runtime_result, "depth_age_frames", depth_age_frames)
    object.__setattr__(runtime_result, "depth_finite", depth_finite)
    object.__setattr__(runtime_result, "depth_complete", depth_complete)
    if isinstance(debug_info, dict):
        timing = getattr(runtime_result, "timing", None) or {}
        debug_info.update(
            capture_frame_id=capture_frame_id,
            depth_frame_id=depth_frame_id,
            depth_age_frames=depth_age_frames,
            depth_complete=int(depth_complete),
            depth_finite=int(depth_finite),
            depth_nonfinite_count=int(timing.get("depth_nonfinite_count", 0)),
            depth_reused_cursor_only=int(bool(depth_reused_cursor_only)),
            media_generation=metadata.get("media_generation"),
            source_frame_index=metadata.get("source_frame_index"),
            source_pts=metadata.get("source_pts"),
            media_playback_fps=metadata.get("media_playback_fps"),
            media_source_fps=metadata.get("media_source_fps"),
            media_terminal_partial=bool(metadata.get("media_terminal_partial", False)),
            media_presentation_deadline=metadata.get("media_presentation_deadline"),
        )


def _attach_pipeline_debug(
    runtime_result,
    *,
    capture_size,
    render_size,
    run_mode,
    render_size_config,
    application_runtime_target=None,
    output_transport=None,
    gpu_required=False,
    depth_backend=None,
) -> None:
    debug_info = getattr(runtime_result, "debug_info", None)
    if not isinstance(debug_info, dict):
        return
    debug_info["capture_size"] = _size_debug_text(capture_size)
    debug_info["render_size"] = _size_debug_text(render_size)
    if isinstance(capture_size, (tuple, list)) and len(capture_size) == 2:
        # What render_size would be without the output limit; OpenXR sizes the screen from it.
        debug_info["uncapped_render_size"] = _size_debug_text(
            resolve_processing_size(capture_size, render_size_config)
        )
    debug_info["gpu_pipeline_required"] = int(bool(gpu_required))
    if depth_backend:
        debug_info["depth_backend_actual"] = str(depth_backend)
    synthesis_backend = (
        debug_info.get("direct_sbs_backend")
        or debug_info.get("warp_composite_backend")
        or debug_info.get("stereo_backend")
    )
    if synthesis_backend:
        debug_info["stereo_backend_actual"] = str(synthesis_backend)
    eye_size = getattr(runtime_result, "output_eye_size", None)
    if not isinstance(eye_size, (tuple, list)) or len(eye_size) != 2:
        display_size = getattr(runtime_result, "output_display_size", None)
        if isinstance(display_size, (tuple, list)) and len(display_size) == 2:
            width, height = int(display_size[0]), int(display_size[1])
            output_format = str(getattr(runtime_result, "output_format", "half_sbs")).casefold()
            if "sbs" in output_format:
                width //= 2
            elif "tab" in output_format:
                height //= 2
            eye_size = (width, height)
    if isinstance(eye_size, (tuple, list)) and len(eye_size) == 2:
        debug_info["output_eye_size"] = _size_debug_text(eye_size)
    runtime_device = _runtime_output_device(runtime_result)
    if runtime_device is not None:
        debug_info["stereo_output_device"] = str(runtime_device)
    debug_info["application_runtime_target"] = _application_target_debug_label(
        run_mode,
        application_runtime_target=application_runtime_target,
    )
    transport = _transport_debug_label(run_mode, output_transport=output_transport)
    debug_info["transport"] = transport
    debug_info["output_transport"] = transport
    if render_size_config is not None:
        debug_info["render_size_policy"] = render_size_config.policy.value
        debug_info["stereo_render_scale"] = render_size_config.scale_factor


def _application_target_debug_label(run_mode, *, application_runtime_target=None) -> str:
    if application_runtime_target:
        return str(application_runtime_target)
    if run_mode == "OpenXR":
        return "openxr"
    if run_mode in {"MJPEG", "RTMP", "Streamer", "MJPEG Streamer", "RTMP Streamer"}:
        return "network_stream"
    return "local_viewer"


def _transport_debug_label(run_mode, *, output_transport=None) -> str:
    if output_transport:
        return str(output_transport)
    return "openxr_swapchain" if run_mode == "OpenXR" else "local_window"


def _size_debug_text(size) -> str:
    if isinstance(size, (tuple, list)) and len(size) == 2:
        try:
            return runtime_output_size_text((int(size[0]), int(size[1])))
        except (TypeError, ValueError):
            pass
    return str(size)


def _run_depth_only(runtime, runtime_rgb) -> None:
    load = getattr(runtime, "load", None)
    if callable(load):
        load()
    predict = getattr(runtime, "_predict_depth_profile")
    predict(runtime_rgb)


def _synchronize_runtime_device(runtime_rgb) -> None:
    device = getattr(runtime_rgb, "device", None)
    if getattr(device, "type", None) != "cuda":
        return
    try:
        import torch

        torch.cuda.synchronize(device)
    except Exception:
        return


def _runtime_sync_after_frame_enabled(ctx: RuntimePipelineContext) -> bool:
    value = str(os.environ.get("D2S_RUNTIME_SYNC_AFTER_FRAME", "0") or "0").strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off", "auto"}:
        return False
    return False


def _runtime_result_cuda_device(runtime_result):
    for name in ("left_eye", "right_eye", "depth", "source_rgb"):
        tensor = getattr(runtime_result, name, None)
        device = getattr(tensor, "device", None)
        if getattr(device, "type", None) == "cuda":
            return device
    return None


def _infer_gpu_vendor(*parts: object) -> str:
    """Infer the active GPU vendor for legacy backend-status telemetry."""
    text = " ".join(str(part or "") for part in parts).casefold()
    if any(token in text for token in ("migraphx", "rocm", "hip")):
        return "amd"
    if any(token in text for token in ("tensorrt", "nvfp4", "nvidia", "cuda")):
        return "nvidia"
    try:
        import torch

        if getattr(getattr(torch, "version", None), "hip", None) is not None:
            return "amd"
        if torch.cuda.is_available():
            return "nvidia"
    except Exception:
        pass
    return "unknown"


def _attach_cuda_ready_event(runtime_result, *, native_hip: bool = False):
    if getattr(runtime_result, "cuda_ready_event", None) is not None:
        return runtime_result
    device = _runtime_result_cuda_device(runtime_result)
    if device is None:
        return runtime_result
    try:
        if native_hip:
            from viewer.rocm_vulkan_interop import RocmCompletionEvent

            event = RocmCompletionEvent.record_current_stream(device)
        else:
            import torch

            event = torch.cuda.Event(blocking=False)
            event.record(torch.cuda.current_stream(device))
        if is_dataclass(runtime_result):
            return replace(runtime_result, cuda_ready_event=event)
        setattr(runtime_result, "cuda_ready_event", event)
    except Exception:
        if native_hip:
            raise
        return runtime_result
    return runtime_result


def _cuda_event_ready(event, *, ctx: RuntimePipelineContext | None = None) -> bool:
    if event is None:
        return True
    if getattr(ctx, "on_rocm_device_error", None) is not None:
        return bool(event.query())
    # Local Viewer packs and copies on the producer's CUDA stream. Publishing
    # unfinished work also bypasses its in-flight bound, so new inference can
    # queue ahead of presentation and leave the Vulkan fence waiting >100 ms.
    # Query completion before publishing/refilling that bounded local pipeline.
    # XR's CUDA adapter instead enqueues an event wait on its consumer stream;
    # retain its GPU-wait handoff and ROCm's existing query/pending behavior.
    local_viewer = str(getattr(ctx, "run_mode", "")).strip().casefold() in {
        "viewer", "local viewer"
    }
    try:
        import torch

        is_rocm = bool(getattr(torch.version, "hip", None))
    except Exception:
        is_rocm = False
    if not local_viewer and not is_rocm and callable(getattr(event, "wait", None)):
        return True
    query = getattr(event, "query", None)
    if not callable(query):
        return True
    try:
        return bool(query())
    except Exception:
        return True


def _runtime_supports_parallel_cuda_pending(ctx: RuntimePipelineContext) -> bool:
    runtime_config = getattr(ctx, "runtime_config", None)
    media_prefetch = _runtime_media_depth_prefetch_enabled(ctx)
    if runtime_config is not None and not (
        bool(getattr(runtime_config, "parallel_inference", False)) or media_prefetch
    ):
        return False
    if not _runtime_parallel_depth_mode_supported(ctx):
        return False
    runtime = ctx.stereo_runtime
    provider = getattr(runtime, "depth_provider", None)
    if int(getattr(provider, "pipeline_slot_count", 1)) < 2:
        return False
    if bool(getattr(getattr(runtime, "config", None), "profile_sync", False)):
        return False
    resolved_backend = str(
        getattr(runtime, "_resolved_stereo_compute_backend", "") or ""
    ).strip().lower()
    if resolved_backend not in {"triton", "cuda", "cuda_triton"}:
        # On macOS the "vulkan" label just means "not triton": synthesis runs
        # the torch-fast backend on MPS (the Vulkan fused kernel path is
        # unavailable without a GLSL compiler), so the presenter-side consumer
        # lease concern does not apply. A two-worker CoreML setting opts in;
        # D2S_RUNTIME_PARALLEL_MPS can explicitly override it.
        import sys as _sys

        # "" is the steady state on the torch-fast path: the resolver only
        # runs for the fused/vulkan kernel attempt, which macOS never takes.
        if not resolved_backend and _sys.platform == "darwin":
            resolved_backend = "vulkan"
        is_mps_mac = _sys.platform == "darwin" and resolved_backend == "vulkan"
        mps_parallel_setting = os.environ.get("D2S_RUNTIME_PARALLEL_MPS")
        if mps_parallel_setting is None:
            runtime_config = getattr(ctx, "runtime_config", None)
            coreml_parallel_requested = bool(
                getattr(runtime_config, "use_coreml", False)
                and getattr(runtime_config, "parallel_inference", False)
                and int(getattr(runtime_config, "parallel_inference_workers", 1) or 1) > 1
            )
            mps_parallel_setting = "1" if coreml_parallel_requested else "0"
        if not (
            is_mps_mac
            and mps_parallel_setting.strip().lower() in {"1", "true", "yes", "on"}
        ):
            # Vulkan deferred stereo has a separate presenter-side consumer lease;
            # keep its depth queue single-pending until that path is made safe.
            return False
    if ctx.run_mode == "OpenXR":
        realtime_config = _openxr_realtime_synthesis_config(
            getattr(runtime, "stereo_config", None)
        )
        if bool(getattr(realtime_config, "temporal", False)):
            return False
        convergence = getattr(realtime_config, "convergence", None)
        if str(getattr(type(convergence), "__module__", "")).startswith("torch"):
            return False
    return True


def _runtime_parallel_depth_mode_supported(ctx: RuntimePipelineContext) -> bool:
    """Gate bounded depth workers to paths with a safe presenter handoff."""
    if ctx.run_mode in {"OpenXR", "Viewer"}:
        return True
    if ctx.run_mode != "Local Viewer" or str(platform.system()).lower() != "darwin":
        return False
    # The macOS Local Viewer passes native CoreML frames directly to Vulkan and
    # releases each CoreML slot as soon as the synchronous pack completes.
    # Other Local Viewer backends still use deferred paths with a presenter
    # consumer lease that is not safe for this overlapping scheduler.
    return bool(getattr(getattr(ctx, "runtime_config", None), "use_coreml", False))


def _runtime_pending_depth_limit(ctx: RuntimePipelineContext | None = None) -> int:
    raw = str(os.environ.get("D2S_RUNTIME_PENDING_CUDA_DEPTH", "auto") or "auto").strip().lower()
    requested: int | None
    try:
        requested = max(1, int(raw))
    except ValueError:
        requested = None
    if ctx is None or not _runtime_supports_parallel_cuda_pending(ctx):
        return 1
    provider = getattr(ctx.stereo_runtime, "depth_provider", None)
    slot_count = max(1, int(getattr(provider, "pipeline_slot_count", 1)))
    if requested is None:
        runtime_config = getattr(ctx, "runtime_config", None)
        media_workers = 2 if _runtime_media_depth_prefetch_enabled(ctx) else 1
        requested = max(
            media_workers,
            int(getattr(runtime_config, "parallel_inference_workers", 1) or 1),
        )
    return min(slot_count, requested)


def _runtime_pending_cuda_wait_s(ctx) -> float:
    raw = os.environ.get("D2S_RUNTIME_PENDING_CUDA_WAIT_MS")
    if raw is None:
        raw = "0"
    try:
        return max(0.0, float(str(raw).strip()) / 1000.0)
    except ValueError:
        return 0.0


def _runtime_max_algorithm_fps(ctx: RuntimePipelineContext) -> float:
    default = "30" if ctx.run_mode == "OpenXR" else "0"
    raw = os.environ.get("D2S_RUNTIME_MAX_ALGO_FPS", default)
    try:
        return max(0.0, float(str(raw).strip()))
    except ValueError:
        return 0.0


def _runtime_motion_gate_enabled(ctx: RuntimePipelineContext) -> bool:
    # Keep the legacy default: frame reuse remains available as an explicit
    # optimization, but must not throttle normal SBS updates by default.
    default = "0"
    return str(os.environ.get("D2S_RUNTIME_MOTION_GATE", default) or default).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _runtime_media_playback_mode(ctx) -> bool:
    return str(getattr(ctx, "capture_mode", "") or "").strip().casefold() in {
        "file",
        "video",
    }


def _media_presentation_preroll_pending(ctx, captured_frame) -> bool:
    if not _runtime_media_playback_mode(ctx) or captured_frame is None:
        return False
    metadata = getattr(captured_frame, "metadata", None)
    return bool(
        isinstance(metadata, dict)
        and metadata.get("media_presentation_clock_pending", False)
    )


def _runtime_media_depth_prefetch_enabled(ctx) -> bool:
    """Use exact future-frame depth jobs only when a safe slot pair exists."""
    # Streaming sinks have no presentation clock to prefetch for: a finished job
    # waited for the next source frame, which halved the delivered frame rate.
    prefetch_off = (
        getattr(ctx, "run_mode", None) == "OpenXR"
        or getattr(ctx, "output_transport", None) == "encoded_stream"
    )
    default = "0" if prefetch_off else "1"
    value = os.environ.get("D2S_MEDIA_DEPTH_PREFETCH", default)
    if str(value or "0").strip().lower() in {"0", "false", "no", "off"}:
        return False
    if not _runtime_media_playback_mode(ctx):
        return False
    runtime = getattr(ctx, "stereo_runtime", None)
    provider = getattr(runtime, "depth_provider", None)
    if int(getattr(provider, "pipeline_slot_count", 1) or 1) < 2:
        return False
    return not bool(getattr(getattr(runtime, "config", None), "profile_sync", False))


def _runtime_parallel_adaptive_backoff_enabled(ctx=None) -> bool:
    value = os.environ.get("D2S_RUNTIME_PARALLEL_ADAPTIVE_BACKOFF")
    if value is None:
        runtime_config = getattr(ctx, "runtime_config", None)
        provider = getattr(getattr(ctx, "stereo_runtime", None), "depth_provider", None)
        enabled_by_coreml_profile = bool(
            ctx is not None
            and getattr(ctx, "run_mode", "") in {"Viewer", "Local Viewer"}
            and getattr(runtime_config, "use_coreml", False)
            and getattr(runtime_config, "parallel_inference", False)
            and int(getattr(runtime_config, "parallel_inference_workers", 1) or 1) > 1
            and int(getattr(provider, "pipeline_slot_count", 1) or 1) > 1
        )
        # Media prefetch must yield immediately when the GPU/presenter says it
        # has no headroom. Keep one effective worker rather than allowing a
        # speculative future-frame queue to compete with playback.
        enabled_by_media_prefetch = bool(
            ctx is not None
            and _runtime_media_playback_mode(ctx)
            and _runtime_media_depth_prefetch_enabled(ctx)
        )
        value = "1" if (enabled_by_coreml_profile or enabled_by_media_prefetch) else "0"
    value = str(value or "0").strip().lower()
    return value in {"1", "true", "yes", "on"}


def _runtime_presenter_backpressure_enabled(ctx: RuntimePipelineContext) -> bool:
    if ctx.run_mode != "OpenXR" or not callable(
        getattr(ctx, "openxr_presenter_pressure", None)
    ):
        return False
    default = "0" if _runtime_media_playback_mode(ctx) else "1"
    value = str(
        os.environ.get("D2S_RUNTIME_PRESENTER_BACKPRESSURE", default) or default
    ).strip().lower()
    return value in {"1", "true", "yes", "on"}


def _runtime_motion_threshold(name: str, default: float) -> float:
    try:
        return max(0.0, float(str(os.environ.get(name, default)).strip()))
    except ValueError:
        return default


def _motion_sample(frame_rgb):
    shape = tuple(getattr(frame_rgb, "shape", ()))
    if len(shape) < 2:
        return None
    try:
        import torch
        if isinstance(frame_rgb, torch.Tensor):
            sample = frame_rgb.detach()
            if sample.ndim == 4:
                sample = sample[0]
            if sample.ndim == 3 and sample.shape[0] in (3, 4):
                h, w = int(sample.shape[1]), int(sample.shape[2])
                sample = sample[:, ::max(1, h // 18), ::max(1, w // 32)]
            elif sample.ndim >= 2:
                h, w = int(sample.shape[0]), int(sample.shape[1])
                sample = sample[::max(1, h // 18), ::max(1, w // 32)]
            is_integer = not torch.is_floating_point(sample)
            # Capture/preprocess backends may reuse the same tensor storage for
            # the next frame. Keep the motion reference independent of it.
            sample = sample.to(dtype=torch.float32).clone()
            return sample / 255.0 if is_integer else sample
    except Exception:
        pass
    try:
        import numpy as np
        sample = np.asarray(frame_rgb)
        if sample.ndim == 4:
            sample = sample[0]
        if sample.ndim == 3 and sample.shape[0] in (3, 4):
            h, w = int(sample.shape[1]), int(sample.shape[2])
            sample = sample[:, ::max(1, h // 18), ::max(1, w // 32)]
        elif sample.ndim >= 2:
            h, w = int(sample.shape[0]), int(sample.shape[1])
            sample = sample[::max(1, h // 18), ::max(1, w // 32)]
        is_integer = np.issubdtype(sample.dtype, np.integer)
        sample = sample.astype("float32", copy=True)
        return sample / 255.0 if is_integer else sample
    except Exception:
        return None


def _motion_score(previous, current) -> float | None:
    if previous is None or current is None:
        return None
    if tuple(getattr(previous, "shape", ())) != tuple(getattr(current, "shape", ())):
        return None
    try:
        import torch
        if isinstance(current, torch.Tensor):
            return float((current - previous).abs().mean().item())
    except Exception:
        pass
    try:
        import numpy as np
        return float(np.mean(np.abs(current - previous)))
    except Exception:
        return None


def _cursor_rgb_sample(frame_rgb):
    """Keep a small GPU-side RGB snapshot for cursor-only WGC frame checks."""
    try:
        import torch
        import torch.nn.functional as F

        if not isinstance(frame_rgb, torch.Tensor) or frame_rgb.device.type != "cuda":
            return None
        sample = frame_rgb.detach()
        if sample.ndim == 3 and sample.shape[0] == 3:
            sample = sample.unsqueeze(0)
        if sample.ndim != 4 or sample.shape[0] != 1 or sample.shape[1] < 3:
            return None
        height, width = int(sample.shape[-2]), int(sample.shape[-1])
        sample_size = (min(432, height), min(768, width))
        sample = F.interpolate(
            sample[:, :3], size=sample_size, mode="area"
        )
        return sample[0].to(dtype=torch.float16).contiguous()
    except Exception:
        return None


def _supports_cursor_depth_reuse(ctx) -> bool:
    return bool(
        getattr(ctx, "run_mode", None) == "OpenXR"
        or getattr(ctx, "output_transport", None) == "local_fullscreen"
    )


def _cursor_only_rgb_change(
    previous,
    current,
    previous_uv,
    current_uv,
    source_size: tuple[int, int],
) -> bool:
    """Return true only when sampled RGB changes stay inside cursor bounds."""
    if (
        previous is None
        or current is None
        or previous_uv is None
        or current_uv is None
        or tuple(getattr(previous, "shape", ())) != tuple(getattr(current, "shape", ()))
    ):
        return False
    try:
        import torch

        changed = torch.any(current != previous, dim=0)
        sample_height, sample_width = int(changed.shape[0]), int(changed.shape[1])
        source_width, source_height = (int(source_size[0]), int(source_size[1]))
        if source_width <= 0 or source_height <= 0:
            return False
        radius_x = max(2, int(round(48.0 * sample_width / source_width)))
        radius_y = max(2, int(round(48.0 * sample_height / source_height)))
        for u, v in (previous_uv, current_uv):
            if not (0.0 <= float(u) <= 1.0 and 0.0 <= float(v) <= 1.0):
                return False
            center_x = int(round(float(u) * (sample_width - 1)))
            center_y = int(round(float(v) * (sample_height - 1)))
            left = max(0, center_x - radius_x)
            right = min(sample_width, center_x + radius_x + 1)
            top = max(0, center_y - radius_y)
            bottom = min(sample_height, center_y + radius_y + 1)
            changed[top:bottom, left:right] = False
        has_changes = torch.any(changed)
        if has_changes.device.type == "cuda":
            # Cursor-only reuse is optional. Do not stall the inference loop
            # waiting for the GPU comparison; if it is still pending, the
            # caller conservatively runs inference for this capture frame.
            if not torch.cuda.current_stream(has_changes.device).query():
                return False
        return not bool(has_changes.item())
    except Exception:
        return False


def _is_fatal_runtime_preparation_error(exc: Exception) -> bool:
    if isinstance(exc, FileNotFoundError):
        return True
    text = str(exc or "").lower()
    if not text:
        return False
    fatal_markers = (
        "unable to resolve infinidepth weights",
        "model directory not found",
        "onnx artifact not found",
        "tensorrt engine not found",
        "download completed but model directory was not found",
        "model weights resolved but model directory was not found",
    )
    return any(marker in text for marker in fatal_markers)


def _cuda_elapsed_ms(events: dict, start: str, end: str) -> float | None:
    first = events.get(start)
    second = events.get(end)
    if first is None or second is None:
        return None
    elapsed_time = getattr(first, "elapsed_time", None)
    if not callable(elapsed_time):
        return None
    try:
        return float(elapsed_time(second))
    except Exception:
        return None


def _cuda_event_complete(event) -> bool:
    query = getattr(event, "query", None)
    if not callable(query):
        return True
    try:
        return bool(query())
    except Exception:
        return False


def _add_cuda_event_timings(ctx: RuntimePipelineContext, runtime_result) -> bool:
    events = getattr(runtime_result, "cuda_timing_events", None)
    if not isinstance(events, dict) or not events:
        return True
    ready_event = getattr(runtime_result, "cuda_ready_event", None)
    if ready_event is not None and not _cuda_event_complete(ready_event):
        return False
    if not all(_cuda_event_complete(event) for event in events.values() if event is not None):
        return False
    for name, start, end in (
        ("rt_gpu_depth", "start", "depth"),
        ("rt_gpu_depth_preprocess", "depth_pre_start", "depth_pre_end"),
        ("rt_gpu_depth_model", "depth_model_start", "depth_model_end"),
        ("rt_gpu_depth_normalize", "depth_norm_start", "depth_norm_end"),
        ("rt_gpu_depth_upsample", "depth_upsample_start", "depth_upsample_end"),
        ("rt_gpu_depth_postprocess", "depth_post_start", "depth_post_end"),
        ("rt_gpu_synth", "depth", "synthesis"),
        ("rt_gpu_synth_scene", "synth_start", "synth_scene"),
        ("rt_gpu_synth_depth_postprocess", "synth_scene", "synth_depth_postprocess"),
        ("rt_gpu_synth_shift_response", "synth_depth_postprocess", "synth_shift_response"),
        ("rt_gpu_synth_depth_shift", "synth_scene", "synth_depth_shift"),
        ("rt_gpu_synth_warp", "synth_depth_shift", "synth_warp"),
        ("rt_gpu_synth_occ", "synth_warp", "synth_occlusion"),
        ("rt_gpu_synth_fill", "synth_occlusion", "synth_hole_fill"),
        ("rt_gpu_synth_refine", "synth_hole_fill", "synth_refine"),
        ("rt_gpu_synth_temporal", "synth_refine", "synth_temporal"),
        ("rt_gpu_synth_output_depth", "synth_temporal", "synth_output_depth"),
        ("rt_gpu_synth_sbs", "synth_output_depth", "synth_sbs"),
        ("rt_gpu_pack", "synthesis", "pack"),
        ("rt_gpu_openxr_pack", "openxr_pack_start", "openxr_pack"),
        ("rt_gpu_total", "start", "end"),
    ):
        elapsed_ms = _cuda_elapsed_ms(events, start, end)
        if elapsed_ms is not None:
            ctx.breakdown_add_time(name, elapsed_ms / 1000.0)
    return True


class RuntimePipelineLoop:
    def __init__(self, context: RuntimePipelineContext):
        self.context = context
        self._logged_rgb_shape = False
        self._logged_drop_only = False
        self._last_render_size = None
        self._native_preflight_size = None
        self._native_preflight_ready = False
        self._last_source_target_key = None
        self._has_source_target_key = False
        self._last_cuda_ready_event = None
        self._pending_runtime_items = []
        self._pending_cuda_timing_results = []
        self._pending_cuda_poll_interval_s = 0.001
        self._last_runtime_motion_sample = None
        self._last_algorithm_output_time = 0.0
        self._cursor_depth_profile = None
        self._cursor_depth_source_frame_id = None
        self._cursor_depth_cache_key = None
        self._cursor_rgb_reference = None
        self._cursor_uv_reference = None
        self._media_depth_profile = None
        self._media_depth_source_frame_id = None
        self._media_depth_cache_key = None
        self._media_depth_context_key = None
        self._media_depth_identity = None
        self._media_depth_generation = None
        self._media_depth_cached_at = 0.0
        self._media_depth_cache_reason = "no_cache"
        self._media_depth_reuse_logged = False
        self._prepared = False
        self._consecutive_runtime_errors = 0
        self._runtime_error_backoff_s = 0.05
        self._runtime_retry_after = 0.0
        self._dual_pending_cooldown_until = 0.0
        self._parallel_depth_scheduler = None
        self._parallel_mps_serial_notice_emitted = False
        self._cadence_governor = None
        self._last_cadence_publish_at = None
        if _env_flag("D2S_CADENCE_GOVERNOR_OBSERVE"):
            try:
                cadence_target_hz = int(
                    os.environ.get("D2S_CADENCE_TARGET_HZ", "72") or 72
                )
            except (TypeError, ValueError):
                cadence_target_hz = 72
            self._cadence_governor = StableCadenceGovernor(
                cadence_target_hz,
                observe_only=True,
            )
        self._parallel_backoff_until = 0.0
        self._parallel_recovery_after = 0.0
        self._presenter_backpressure_active = False
        self._preprocess_diagnostic_saved = False
        self._preprocess_diagnostic_first_frame_time = None
        self._backend_status_emitted = False
        self._backend_status_deferred_frames = 0

    def _observe_cadence_governor(self, debug_info, published_at: float) -> None:
        if getattr(self, "_cadence_governor", None) is None or not isinstance(debug_info, dict):
            return
        previous_publish_at = getattr(self, "_last_cadence_publish_at", None)
        self._last_cadence_publish_at = published_at
        frame_time_ms = 0.0
        source = "completion"
        if previous_publish_at is not None:
            period_ms = max(0.0, (published_at - previous_publish_at) * 1000.0)
            if 0.0 < period_ms <= 2000.0:
                frame_time_ms = period_ms
                source = "period"
            else:
                debug_info["stable_cadence_publish_gap"] = 1
        if frame_time_ms <= 0.0:
            try:
                frame_time_ms = max(
                    0.0, float(debug_info.get("runtime_completion_ms", 0.0) or 0.0)
                )
            except (TypeError, ValueError):
                frame_time_ms = 0.0
        pending_depth = (
            len(self._parallel_depth_scheduler.pending)
            if getattr(self, "_parallel_depth_scheduler", None) is not None
            else 0
        )
        dropped_depth = (
            int(self._parallel_depth_scheduler.dropped)
            if getattr(self, "_parallel_depth_scheduler", None) is not None
            else 0
        )
        try:
            depth_age_ms = max(
                0.0,
                float(debug_info.get("capture_to_runtime_ready_ms", 0.0) or 0.0),
            )
        except (TypeError, ValueError):
            depth_age_ms = 0.0
        cadence_decision = self._cadence_governor.observe(
            frame_time_ms,
            queue_depth=pending_depth,
            depth_age_ms=depth_age_ms,
            dropped_frames=dropped_depth,
        )
        debug_info["stable_cadence_active_hz"] = int(cadence_decision.active_hz)
        debug_info["stable_cadence_proposed_hz"] = int(cadence_decision.proposed_hz)
        debug_info["stable_cadence_reason"] = cadence_decision.reason
        debug_info["stable_cadence_changed"] = int(cadence_decision.changed)
        debug_info["stable_cadence_depth_queue"] = int(pending_depth)
        debug_info["stable_cadence_dropped"] = int(dropped_depth)
        debug_info["stable_cadence_frame_ms"] = float(cadence_decision.frame_time_ms)
        debug_info["stable_cadence_budget_ms"] = float(cadence_decision.budget_ms)
        debug_info["stable_cadence_over_budget_streak"] = int(
            cadence_decision.over_budget_streak
        )
        debug_info["stable_cadence_headroom_streak"] = int(
            cadence_decision.headroom_streak
        )
        debug_info["stable_cadence_age_ms"] = float(cadence_decision.depth_age_ms)
        debug_info["stable_cadence_source"] = source

    def _clear_cursor_depth_cache(self) -> None:
        self._cursor_depth_profile = None
        self._cursor_depth_source_frame_id = None
        self._cursor_depth_cache_key = None
        self._cursor_rgb_reference = None
        self._cursor_uv_reference = None

    def _clear_media_depth_cache(self) -> None:
        self._media_depth_profile = None
        self._media_depth_source_frame_id = None
        self._media_depth_cache_key = None
        self._media_depth_context_key = None
        self._media_depth_identity = None
        self._media_depth_generation = None
        self._media_depth_cached_at = 0.0
        self._media_depth_cache_reason = "no_cache"

    @staticmethod
    def _is_video_media_frame(captured_frame: CapturedFrame | None) -> bool:
        return bool(
            captured_frame is not None
            and str(captured_frame.capture_mode or "").casefold() == "video"
        )

    @classmethod
    def _exact_video_frame_identity(cls, captured_frame: CapturedFrame | None):
        if not cls._is_video_media_frame(captured_frame):
            return None
        metadata = (
            captured_frame.metadata if isinstance(captured_frame.metadata, dict) else {}
        )
        generation = metadata.get("media_generation")
        frame_index = metadata.get("source_frame_index")
        source_pts = metadata.get("source_pts")
        if generation is None or frame_index is None or source_pts is None:
            return None
        try:
            generation = int(generation)
            frame_index = int(frame_index)
            source_pts = float(source_pts)
        except (TypeError, ValueError):
            return None
        if generation < 0 or frame_index < 0 or not math.isfinite(source_pts):
            return None
        return (generation, frame_index, round(source_pts, 6))

    @staticmethod
    def _media_depth_reuse_max_age_s() -> float:
        # A 4K/518 depth update can take substantially longer than a video
        # display period. Keep the last profile long enough for playback to
        # continue at the highest measured stable cadence; callers can tighten
        # this through the existing environment override.
        try:
            value_ms = float(
                os.environ.get("D2S_MEDIA_DEPTH_REUSE_MAX_AGE_MS", "500") or 500
            )
        except (TypeError, ValueError):
            value_ms = 250.0
        return max(0.0, min(10000.0, value_ms)) / 1000.0

    @staticmethod
    def _media_depth_temporal_reuse_enabled(ctx: RuntimePipelineContext) -> bool:
        # Reusing depth from a different video timestamp makes foreground edges
        # judder independently of the RGB frame. Match depth to the exact media
        # identity by default; cross-frame reuse remains explicit opt-in.
        raw = os.environ.get("D2S_MEDIA_DEPTH_TEMPORAL_REUSE")
        return str(raw or "0").strip().lower() in {"1", "true", "yes", "on"}

    def _media_depth_reuse_candidate(
        self,
        ctx: RuntimePipelineContext,
        captured_frame: CapturedFrame | None,
        frame_rgb,
        render_size: tuple[int, int],
        source_target_key,
    ):
        if bool(getattr(ctx, "media_depth_reuse_disabled", False)):
            self._clear_media_depth_cache()
            self._media_depth_cache_reason = "fresh_only"
            return None
        identity = self._exact_video_frame_identity(captured_frame)
        if identity is None:
            self._clear_media_depth_cache()
            self._media_depth_cache_reason = "missing_identity"
            return None
        if self._media_depth_profile is None or self._media_depth_cache_key is None:
            self._media_depth_cache_reason = "no_cached_profile"
            return None
        if getattr(self, "_media_depth_generation", None) is None and self._media_depth_identity is not None:
            self._media_depth_generation = self._media_depth_identity[0]
        if getattr(self, "_media_depth_context_key", None) is None:
            self._media_depth_context_key = self._media_depth_cache_key[0]
        generation = identity[0]
        context_key = self._build_cursor_depth_cache_key(
            ctx, captured_frame, frame_rgb, render_size, source_target_key
        )
        if getattr(self, "_media_depth_generation", None) is not None and generation != self._media_depth_generation:
            self._clear_media_depth_cache()
            self._media_depth_cache_reason = "generation_mismatch"
            return None
        if getattr(self, "_media_depth_context_key", None) != context_key:
            self._clear_media_depth_cache()
            self._media_depth_cache_reason = "context_or_settings_mismatch"
            return None
        age_s = time.perf_counter() - float(self._media_depth_cached_at or 0.0)
        if age_s < 0.0 or age_s > self._media_depth_reuse_max_age_s():
            self._clear_media_depth_cache()
            self._media_depth_cache_reason = "age_expired"
            return None
        exact = identity == self._media_depth_identity
        if not exact and not self._media_depth_temporal_reuse_enabled(ctx):
            self._clear_media_depth_cache()
            self._media_depth_cache_reason = "identity_mismatch"
            return None
        self._media_depth_cache_reason = "exact_match" if exact else "temporal_reuse"
        return (
            self._media_depth_profile,
            self._media_depth_source_frame_id,
            age_s,
        )

    def _commit_media_depth_cache(
        self,
        ctx: RuntimePipelineContext,
        captured_frame: CapturedFrame | None,
        frame_rgb,
        render_size: tuple[int, int],
        source_target_key,
        runtime_result,
        *,
        reused: bool,
        depth_profile=None,
    ) -> None:
        if not self._is_video_media_frame(captured_frame):
            self._clear_media_depth_cache()
            return
        if reused:
            return
        identity = self._exact_video_frame_identity(captured_frame)
        if identity is None:
            self._clear_media_depth_cache()
            return
        profile = depth_profile or getattr(runtime_result, "depth_profile", None)
        if profile is None:
            self._clear_media_depth_cache()
            return
        metadata = (
            captured_frame.metadata if isinstance(captured_frame.metadata, dict) else {}
        )
        try:
            source_frame_id = int(metadata.get("capture_frame_id"))
        except (TypeError, ValueError):
            source_frame_id = None
        self._media_depth_profile = profile
        self._media_depth_source_frame_id = source_frame_id
        self._media_depth_identity = identity
        self._media_depth_generation = identity[0]
        self._media_depth_context_key = self._build_cursor_depth_cache_key(
            ctx, captured_frame, frame_rgb, render_size, source_target_key
        )
        self._media_depth_cache_key = (
            self._media_depth_context_key,
            identity,
        )
        self._media_depth_cached_at = time.perf_counter()
        self._media_depth_cache_reason = "cached_exact_frame"

    @staticmethod
    def _build_cursor_depth_cache_key(
        ctx: RuntimePipelineContext,
        captured_frame: CapturedFrame,
        frame_rgb,
        render_size: tuple[int, int],
        source_target_key,
    ):
        runtime = ctx.stereo_runtime
        depth_config = getattr(runtime, "depth_config", None)
        runtime_config = getattr(runtime, "config", None)
        return (
            tuple(render_size),
            tuple(captured_frame.capture_size or ()),
            source_target_key,
            int(getattr(runtime, "active_settings_version", 0) or 0),
            str(getattr(depth_config, "model_name", getattr(runtime_config, "depth_model", ""))),
            str(getattr(depth_config, "resolution", getattr(runtime_config, "depth_resolution", ""))),
            str(getattr(depth_config, "backend", getattr(runtime_config, "backend", ""))),
            str(getattr(frame_rgb, "device", "")),
        )

    def _cursor_depth_reuse_candidate(
        self,
        ctx: RuntimePipelineContext,
        captured_frame: CapturedFrame | None,
        frame_rgb,
        render_size: tuple[int, int],
        source_target_key,
        *,
        allow_reuse: bool = True,
    ):
        metadata = (
            captured_frame.metadata
            if captured_frame is not None and isinstance(captured_frame.metadata, dict)
            else {}
        )
        runtime = ctx.stereo_runtime
        stereo_config = getattr(runtime, "stereo_config", None)
        if (
            not _supports_cursor_depth_reuse(ctx)
            or captured_frame is None
            or captured_frame.capture_tool not in {"WindowsCaptureCUDA", "WindowsCaptureROCm"}
            or str(captured_frame.capture_mode).lower() != "monitor"
            or not metadata.get("cursor_capture")
            or bool(getattr(stereo_config, "temporal", False))
        ):
            self._clear_cursor_depth_cache()
            return None
        cursor_uv = metadata.get("cursor_position_uv")
        if not isinstance(cursor_uv, (tuple, list)) or len(cursor_uv) != 2:
            self._clear_cursor_depth_cache()
            return None
        try:
            cursor_uv = (float(cursor_uv[0]), float(cursor_uv[1]))
        except (TypeError, ValueError):
            self._clear_cursor_depth_cache()
            return None
        if not all(0.0 <= coordinate <= 1.0 for coordinate in cursor_uv):
            self._clear_cursor_depth_cache()
            return None
        sample = _cursor_rgb_sample(frame_rgb)
        if sample is None:
            self._clear_cursor_depth_cache()
            return None
        cache_key = self._build_cursor_depth_cache_key(
            ctx, captured_frame, frame_rgb, render_size, source_target_key
        )
        source_size = (int(render_size[0]), int(render_size[1]))
        can_reuse = bool(
            allow_reuse
            and self._cursor_depth_profile is not None
            and self._cursor_depth_cache_key == cache_key
            and _cursor_only_rgb_change(
                self._cursor_rgb_reference,
                sample,
                self._cursor_uv_reference,
                cursor_uv,
                source_size,
            )
        )
        return {
            "sample": sample,
            "cursor_uv": cursor_uv,
            "cache_key": cache_key,
            "capture_frame_id": metadata.get("capture_frame_id"),
            "reuse": can_reuse,
        }

    def _commit_cursor_depth_candidate(self, candidate, runtime_result, *, reused: bool) -> None:
        if candidate is None:
            return
        self._cursor_rgb_reference = candidate["sample"]
        self._cursor_uv_reference = candidate["cursor_uv"]
        self._cursor_depth_cache_key = candidate["cache_key"]
        if reused:
            return
        profile = getattr(runtime_result, "depth_profile", None)
        if profile is None:
            self._clear_cursor_depth_cache()
            return
        self._cursor_depth_profile = profile
        try:
            self._cursor_depth_source_frame_id = int(candidate["capture_frame_id"])
        except (TypeError, ValueError):
            self._cursor_depth_source_frame_id = None

    def _emit_backend_status_once(self, debug_info: dict | None) -> None:
        if self._backend_status_emitted or not isinstance(debug_info, dict):
            return
        # Capture backends attach zero-copy metadata only after their initial
        # session/exclusion setup. Emitting the one-shot status on that first
        # pre-ready frame showed zero_copy=false and fallback=true for
        # local-screen even though streaming zero-copy was active afterwards.
        capture_mode = str(debug_info.get("capture_mode", "") or "").strip().casefold()
        capture_telemetry_ready = (
            "capture_zero_copy" in debug_info
            or "capture_zero_copy_ready" in debug_info
        )
        if (
            capture_mode not in {"", "video", "image"}
            and not capture_telemetry_ready
            and not debug_info.get("capture_fallback_reason")
        ):
            deferred = int(getattr(self, "_backend_status_deferred_frames", 0)) + 1
            self._backend_status_deferred_frames = deferred
            if deferred < 30:
                return
        runtime = self.context.stereo_runtime
        provider_report = {}
        try:
            provider_report = dict(runtime.provider_report())
        except Exception as exc:
            provider_report = {"fallback_reason": f"provider_report_failed: {type(exc).__name__}: {exc}"}
        attempts = provider_report.get("attempts") or []
        capture_reason = debug_info.get("capture_fallback_reason")
        directml_reason = debug_info.get("directml_fallback_reason") or debug_info.get(
            "directml_resource_reason"
        )
        stereo_reason = str(
            getattr(runtime, "_stereo_compute_backend_reason", "") or ""
        )
        native_coreml_vulkan = bool(
            debug_info.get("native_coreml_io")
            and str(debug_info.get("runtime_output_pack_backend", "")).startswith(
                "native_coreml_metal"
            )
        )
        native_coreml_local_metal = bool(
            native_coreml_vulkan
            and debug_info.get("native_coreml_deferred_warp")
        )
        fallback_reasons = []
        if provider_report.get("fallback_reason"):
            fallback_reasons.append(str(provider_report["fallback_reason"]))
        if capture_reason:
            fallback_reasons.append(str(capture_reason))
        if directml_reason and str(directml_reason) not in fallback_reasons:
            fallback_reasons.append(str(directml_reason))
        mac_fused_viewer = (
            platform.system() == "Darwin"
            and debug_info.get("sbs_backend") == "metal_shader_warp"
            and os.environ.get("D2S_MAC_VIEWER", "vulkan").strip().lower() == "vulkan"
            and os.environ.get("D2S_VK_FUSED_WARP", "1") not in {"0", "false", "off"}
        )
        direct_sbs_backend = str(debug_info.get("sbs_backend") or "").strip()
        direct_sbs_backend_present = direct_sbs_backend not in {
            "",
            "none",
            "unknown",
            "not_used",
            "not_attempted",
        }
        if (
            stereo_reason
            and stereo_reason not in {"selected_by_priority", "explicit_request"}
            and not (mac_fused_viewer and stereo_reason == "not_resolved")
            and not (native_coreml_vulkan and stereo_reason == "not_resolved")
            # Some direct synthesis paths (Triton fused SBS / half SBS) do not
            # call _resolve_stereo_compute_backend(), so the lazy reason stays
            # "not_resolved" even though a concrete GPU SBS backend just ran.
            # That is a successful direct path, not a fallback.
            and not (direct_sbs_backend_present and stereo_reason == "not_resolved")
        ):
            fallback_reasons.append(stereo_reason)
        gpu_copy_count = debug_info.get("capture_gpu_copy_count")
        try:
            gpu_copy_count = int(gpu_copy_count) if gpu_copy_count is not None else 0
        except (TypeError, ValueError):
            gpu_copy_count = 0
        gpu_to_cpu = bool(debug_info.get("capture_gpu_to_cpu", False))
        directml_gpu_to_cpu = bool(debug_info.get("directml_gpu_to_cpu", False))
        zero_copy = bool(
            debug_info.get("capture_zero_copy", False)
            and debug_info.get("capture_zero_copy_ready", False)
            and not gpu_to_cpu
        )
        stereo_backend = debug_info.get("stereo_compute_backend") or getattr(
            runtime, "_resolved_stereo_compute_backend", None
        )
        if not stereo_backend and direct_sbs_backend_present:
            stereo_backend = direct_sbs_backend
        elif not stereo_backend:
            stereo_backend = "unknown"
        if mac_fused_viewer and stereo_reason == "not_resolved":
            stereo_backend = "mps_fused_vulkan"
        if native_coreml_local_metal:
            stereo_backend = "coreml_metal_local"
        elif native_coreml_vulkan:
            stereo_backend = "coreml_metal_vulkan"
        depth_backend = str(
            provider_report.get("depth_backend")
            or debug_info.get("depth_backend_resolved")
            or debug_info.get("runtime_depth_backend")
            or "unknown"
        )
        runtime_device = str(getattr(getattr(runtime, "config", None), "device", "") or "")
        gpu_vendor = (
            debug_info.get("gpu_vendor")
            or provider_report.get("gpu_vendor")
            or getattr(getattr(runtime, "config", None), "gpu_vendor", None)
        )
        vendor_key = str(gpu_vendor or "").strip().casefold()
        if vendor_key in {"", "none", "unknown"}:
            gpu_vendor = _infer_gpu_vendor(depth_backend, stereo_backend, runtime_device)
        elif vendor_key in {"amd", "nvidia"}:
            gpu_vendor = vendor_key
        status_stereo_backend = stereo_backend
        if gpu_vendor == "amd" and str(stereo_backend).strip().casefold() == "cuda_triton":
            # The Triton kernels execute through HIP on ROCm; keep the
            # internal enum unchanged and label only the status payload.
            status_stereo_backend = "rocm_triton"
        coreml_requested = (
            native_coreml_vulkan or str(depth_backend).strip().casefold() == "coreml"
        )
        payload = {
            "os": platform.system(),
            "device": runtime_device,
            "capture_mode": debug_info.get("capture_mode"),
            "capture_tool": debug_info.get("capture_tool"),
            "capture_frame_status": debug_info.get("capture_frame_status"),
            "depth_backend": depth_backend,
            "stereo_backend": status_stereo_backend,
            "stereo_backend_reason": (
                "mps_fused_vulkan" if mac_fused_viewer and stereo_reason == "not_resolved"
                else "native_coreml_metal_deferred_warp" if native_coreml_local_metal
                else "native_coreml_metal_vulkan_gpu_warp_host_handoff" if native_coreml_vulkan
                else "frame_sbs_backend_selected"
                if stereo_reason == "not_resolved" and direct_sbs_backend_present
                else stereo_reason or "not_reported"
            ),
            "sbs_backend": direct_sbs_backend or None,
            "fallback": bool(attempts or fallback_reasons),
            "coreml_fallback": bool(
                coreml_requested
                and (
                    not native_coreml_vulkan
                    or str(depth_backend).strip().casefold() != "coreml"
                    or provider_report.get("fallback_reason")
                )
            ),
            "fallback_reasons": fallback_reasons,
            "adapter_luid": debug_info.get("capture_adapter_luid"),
            "adapter_uuid": debug_info.get("capture_adapter_uuid"),
            "pci_bdf": debug_info.get("capture_pci_bdf"),
            "adapter_identity": debug_info.get("capture_adapter_identity"),
            "gpu_vendor": gpu_vendor,
            "resource_kind": debug_info.get("capture_resource_kind"),
            "resource_format": debug_info.get("capture_resource_format"),
            "capture_size": debug_info.get("capture_size"),
            "output_format": debug_info.get("runtime_output_format"),
            "depth_finite": bool(debug_info.get("depth_finite", True)),
            "depth_nonfinite_count": int(
                debug_info.get("native_coreml_nonfinite_count", 0) or 0
            ),
            "gpu_to_cpu": gpu_to_cpu or directml_gpu_to_cpu,
            "gpu_copy_count": gpu_copy_count,
            "directml_gpu_copy_count": debug_info.get("directml_gpu_copy_count", 0),
            "zero_copy": zero_copy and bool(
                debug_info.get("directml_zero_copy_ready", True)
            ),
            "zero_copy_ready": bool(debug_info.get("capture_zero_copy_ready", False)),
            "directml_zero_copy_ready": bool(
                debug_info.get("directml_zero_copy_ready", False)
            ),
            "directml_resource_mode": debug_info.get("directml_resource_mode"),
            "coreml_input_shared": int(bool(debug_info.get("native_coreml_input_shared", False))),
            "coreml_output_backing_used": int(
                bool(debug_info.get("native_coreml_output_backing", False))
            ),
            "coreml_output_zero_copy": int(
                bool(debug_info.get("native_coreml_output_zero_copy", False))
            ),
            "metal_vulkan_alias": bool(
                debug_info.get("native_coreml_metal_vulkan_alias", False)
            ),
            "metal_vulkan_host_handoff_copy_count": int(
                debug_info.get("native_coreml_host_handoff_copy_count", 0) or 0
            ),
            "metal_vulkan_gpu_copy_count": int(
                debug_info.get("native_coreml_gpu_copy_count", 0) or 0
            ),
        }
        try:
            print(
                "[D2S_BACKEND_STATUS] "
                + json.dumps(payload, ensure_ascii=False, sort_keys=True),
                flush=True,
            )
            self._backend_status_emitted = True
        except (TypeError, ValueError) as exc:
            print(
                "[D2S_BACKEND_STATUS] "
                + json.dumps(
                    {"fallback": True, "fallback_reasons": [f"serialization: {exc}"]},
                    ensure_ascii=False,
                ),
                flush=True,
            )
            self._backend_status_emitted = True

    def _presenter_pressure_active(self) -> bool:
        ctx = self.context
        active = False
        if _runtime_presenter_backpressure_enabled(ctx):
            try:
                active = bool(ctx.openxr_presenter_pressure())
            except Exception:
                active = False
        self._presenter_backpressure_active = active
        return active

    def _pending_depth_limit(self) -> int:
        limit = _runtime_pending_depth_limit(self.context)
        if limit > 1 and time.perf_counter() < self._dual_pending_cooldown_until:
            return 1
        if limit > 1 and self._presenter_pressure_active():
            return 1
        scheduler = getattr(self, "_parallel_depth_scheduler", None)
        if limit > 1 and scheduler is not None:
            return min(limit, scheduler.effective_limit)
        return limit

    @staticmethod
    def _parallel_slot_wait_backoff_ms() -> float:
        try:
            return max(0.0, float(os.environ.get("D2S_RUNTIME_PARALLEL_SLOT_WAIT_BACKOFF_MS", "12")))
        except (TypeError, ValueError):
            return 12.0

    @staticmethod
    def _parallel_backoff_duration_s() -> float:
        try:
            return max(0.1, float(os.environ.get("D2S_RUNTIME_PARALLEL_BACKOFF_S", "1.5")))
        except (TypeError, ValueError):
            return 1.5

    def _parallel_reduce_for_pressure(self, reason: str) -> None:
        ctx = self.context
        scheduler = getattr(self, "_parallel_depth_scheduler", None)
        if (
            scheduler is None
            or scheduler.effective_limit <= 1
            or not _runtime_parallel_adaptive_backoff_enabled(ctx)
        ):
            return
        now = time.perf_counter()
        changed = scheduler.set_effective_limit(scheduler.effective_limit - 1)
        self._parallel_backoff_until = now + self._parallel_backoff_duration_s()
        self._parallel_recovery_after = self._parallel_backoff_until
        if changed:
            self.context.source_stat_inc(
                "runtime_parallel_backoff",
                reason=reason,
                active_workers=scheduler.effective_limit,
            )
            self.context.breakdown_inc("runtime_parallel_backoff")
            print(
                f"[RuntimePipeline] Parallel depth backoff: reason={reason} "
                f"effective_workers={scheduler.effective_limit}/{scheduler.worker_count}",
                flush=True,
            )

    def _parallel_recover_if_ready(self) -> None:
        ctx = self.context
        scheduler = getattr(self, "_parallel_depth_scheduler", None)
        if (
            scheduler is None
            or scheduler.effective_limit >= scheduler.worker_count
            or not _runtime_parallel_adaptive_backoff_enabled(ctx)
        ):
            return
        now = time.perf_counter()
        if now < self._parallel_recovery_after:
            return
        if scheduler.set_effective_limit(scheduler.effective_limit + 1):
            self._parallel_backoff_until = 0.0
            self._parallel_recovery_after = now + self._parallel_backoff_duration_s()
            self.context.source_stat_inc(
                "runtime_parallel_recovery",
                active_workers=scheduler.effective_limit,
            )
            self.context.breakdown_inc("runtime_parallel_recovery")
            print(
                f"[RuntimePipeline] Parallel depth recovery: effective_workers="
                f"{scheduler.effective_limit}/{scheduler.worker_count}",
                flush=True,
            )

    def _rebuild_after_consecutive_failures(self) -> None:
        threshold_text = os.environ.get("D2S_RUNTIME_REBUILD_AFTER_ERRORS", "3")
        try:
            threshold = max(1, int(threshold_text))
        except (TypeError, ValueError):
            threshold = 3
        if self._consecutive_runtime_errors < threshold:
            return
        if bool(getattr(self, "_runtime_retry_after", 0.0)):
            return
        rebuild = getattr(self.context.stereo_runtime, "_rebuild_depth_provider", None)
        if not callable(rebuild):
            self.context.source_stat_inc("runtime_rebuild_unavailable")
            self._consecutive_runtime_errors = 0
            return
        try:
            rebuild()
            reset_temporal = getattr(self.context.stereo_runtime, "reset_temporal", None)
            if callable(reset_temporal):
                reset_temporal()
            self.context.source_stat_inc("runtime_adapter_rebuilds")
            print(
                "[RuntimePipeline] depth provider rebuilt after consecutive failures",
                flush=True,
            )
        except Exception as rebuild_error:
            self.context.source_stat_inc(
                "runtime_rebuild_errors",
                last_error=f"{type(rebuild_error).__name__}: {rebuild_error}",
            )
            print(
                f"[RuntimePipeline] Provider rebuild failed: {type(rebuild_error).__name__}: {rebuild_error}",
                flush=True,
            )
        finally:
            self._consecutive_runtime_errors = 0

    @staticmethod
    def _is_model_network_error(exc: Exception) -> bool:
        message = str(exc).casefold()
        network_markers = (
            "unable to access model download endpoints",
            "couldn't connect to '",
            "could not connect to '",
            "connectionerror",
            "connection refused",
            "name or service not known",
            "temporary failure in name resolution",
            "getaddrinfo failed",
            "network is unreachable",
            "max retries exceeded",
        )
        return any(marker in message for marker in network_markers)

    def _defer_model_network_retry(self, exc: Exception) -> bool:
        if not self._is_model_network_error(exc):
            self._runtime_retry_after = 0.0
            self._runtime_error_backoff_s = 0.05
            return False
        delay = float(getattr(self, "_runtime_error_backoff_s", 0.05))
        delay = max(1.0, min(60.0, delay))
        self._runtime_retry_after = time.perf_counter() + delay
        self._runtime_error_backoff_s = min(60.0, delay * 2.0)
        self._consecutive_runtime_errors = 0
        self.context.source_stat_inc(
            "runtime_model_network_retry_deferred",
            retry_delay_s=delay,
        )
        print(
            "[RuntimePipeline] Model cache unavailable and download endpoint is "
            f"offline; next retry in {delay:.0f}s",
            flush=True,
        )
        return True

    def _ensure_parallel_depth_scheduler(self) -> None:
        if getattr(self, "_parallel_depth_scheduler", None) is not None:
            return
        ctx = self.context
        runtime_config = getattr(ctx, "runtime_config", None)
        provider = getattr(ctx.stereo_runtime, "depth_provider", None)
        requested_workers = max(1, min(
            3,
            max(
                2 if _runtime_media_depth_prefetch_enabled(ctx) else 1,
                int(getattr(runtime_config, "parallel_inference_workers", 1) or 1),
            ),
        ))
        # Local Viewer CoreML inference and the native Metal SBS packer share
        # the Apple GPU/ANE budget. A warmed 60 Hz 1080p test showed that two
        # concurrent inference workers reduced throughput and raised pack p95
        # from ~12 ms to ~23 ms. Keep this path serial by default; retain an
        # explicit opt-in for machines where parallel CoreML is faster.
        if (
            requested_workers > 1
            and ctx.run_mode == "Local Viewer"
            and str(platform.system()).lower() == "darwin"
            and bool(getattr(runtime_config, "use_coreml", False))
            and not _env_flag("D2S_RUNTIME_PARALLEL_MPS")
        ):
            requested_workers = 1
            if not self._parallel_mps_serial_notice_emitted:
                print(
                    "[RuntimePipeline] Local Viewer CoreML uses one depth worker "
                    "to preserve Metal SBS throughput; set "
                    "D2S_RUNTIME_PARALLEL_MPS=1 to opt into parallel inference.",
                    flush=True,
                )
                self._parallel_mps_serial_notice_emitted = True
        if (
            not _runtime_parallel_depth_mode_supported(ctx)
            or not (
                bool(getattr(runtime_config, "parallel_inference", False))
                or _runtime_media_depth_prefetch_enabled(ctx)
            )
            or min(int(getattr(provider, "pipeline_slot_count", 1)), requested_workers) < 2
            or bool(getattr(getattr(ctx.stereo_runtime, "config", None), "profile_sync", False))
        ):
            return
        try:
            workers = min(int(getattr(provider, "pipeline_slot_count", 1)), requested_workers)
            self._parallel_depth_scheduler = _ParallelDepthScheduler(ctx.stereo_runtime, workers)
            ctx.source_stat_inc("runtime_parallel_workers", active_workers=workers)
            print(
                f"[RuntimePipeline] Parallel depth scheduler enabled: workers={workers} slots="
                f"{int(getattr(provider, 'pipeline_slot_count', 1))}",
                flush=True,
            )
        except Exception as exc:
            self._parallel_depth_scheduler = None
            ctx.source_stat_inc("runtime_parallel_backend_fallback", last_error=str(exc))
            print(f"[RuntimePipeline] Parallel depth scheduler unavailable: {type(exc).__name__}: {exc}", flush=True)

    def prepare(self) -> None:
        if self._prepared:
            return
        load = getattr(self.context.stereo_runtime, "load", None)
        if callable(load):
            load()
        # Build the native Core ML bridge before capture starts when the
        # configured render size is fixed.  Bridge/model creation can take
        # seconds on the first run and must not consume the live-frame budget.
        ctx = self.context
        render_config = getattr(ctx, "render_size_config", None)
        _prewarm_gpu_runtime_before_capture(ctx, render_config)
        native_ready = getattr(ctx.stereo_runtime, "native_coreml_io_ready", None)
        if (
            _native_coreml_capture_enabled(ctx)
            and callable(native_ready)
            and render_config is not None
        ):
            capture_hint = getattr(ctx, "capture_size_hint", None)
            try:
                native_preflight_key = _resolve_pipeline_render_size(
                    capture_hint,
                    render_config,
                    getattr(ctx, "render_size_limit", None),
                )
            except (TypeError, ValueError):
                native_preflight_key = None
            if native_preflight_key is not None and min(native_preflight_key) > 0:
                native_preflight_start = time.perf_counter()
                self._native_preflight_ready = bool(native_ready(native_preflight_key))
                ctx.breakdown_add_time(
                    "rt_native_preflight",
                    time.perf_counter() - native_preflight_start,
                )
                self._native_preflight_size = native_preflight_key
        self._ensure_parallel_depth_scheduler()
        self._prepared = True

    def _publish_runtime_item(self, item) -> None:
        ctx = self.context
        self._pending_cuda_poll_interval_s = 0.001
        runtime_result, capture_start_time, process_latency, runtime_latency, pending_since = item
        debug_info = getattr(runtime_result, "debug_info", None)
        capture_timestamp_source = (
            debug_info.get("capture_timestamp_source")
            if isinstance(debug_info, dict)
            else None
        )
        try:
            object.__setattr__(runtime_result, "capture_timestamp", float(capture_start_time))
            if capture_timestamp_source:
                object.__setattr__(
                    runtime_result,
                    "capture_timestamp_source",
                    str(capture_timestamp_source),
                )
        except (AttributeError, TypeError, ValueError):
            if isinstance(debug_info, dict):
                debug_info["capture_timestamp"] = float(capture_start_time)
        queue_put_start_time = time.perf_counter()
        if not _add_cuda_event_timings(ctx, runtime_result):
            self._pending_cuda_timing_results.append(runtime_result)
        if isinstance(debug_info, dict):
            published_at = time.perf_counter()
            debug_info["viewer_ready_at"] = published_at
            # Dispatch time alone excludes asynchronous CUDA execution. The
            # completion gate has now observed the ready event, so record that
            # wait separately and stamp actual availability in every run mode.
            # OpenXR previously omitted these fields, which made cadence-policy
            # input look like the short enqueue segment instead of end-to-end
            # frame latency.
            gpu_wait_ms = (
                max(0.0, (published_at - pending_since) * 1000.0)
                if pending_since is not None else 0.0
            )
            debug_info["runtime_gpu_wait_ms"] = gpu_wait_ms
            debug_info["runtime_completion_ms"] = max(0.0, runtime_latency * 1000.0) + gpu_wait_ms
            debug_info["capture_to_runtime_ready_ms"] = max(
                0.0, (published_at - capture_start_time) * 1000.0
            )
            debug_info["runtime_ready_at"] = published_at
            self._observe_cadence_governor(debug_info, published_at)
            breakdown_add_runtime_timing = getattr(
                ctx, "breakdown_add_runtime_timing", None
            )
            if callable(breakdown_add_runtime_timing):
                breakdown_add_runtime_timing(runtime_result)
        try:
            runtime_q_was_full = ctx.runtime_q.full()
        except Exception:
            runtime_q_was_full = False
        ctx.queue_put_latest(ctx.runtime_q, (runtime_result, capture_start_time))
        ready_event = getattr(ctx, "runtime_ready_event", None)
        if ready_event is not None:
            ready_event.set()
        if runtime_q_was_full and not bool(getattr(ctx.runtime_q, "_d2s_ordered", False)):
            ctx.breakdown_inc("runtime_overwrite")
            ctx.source_stat_inc("runtime_overwrite")
            if _runtime_pending_depth_limit(ctx) > 1:
                self._dual_pending_cooldown_until = time.perf_counter() + 1.0
                self._parallel_reduce_for_pressure("output_queue_full")
                ctx.breakdown_inc("runtime_pending_cuda_backoff")
                ctx.source_stat_inc("runtime_pending_cuda_backoff")
        ctx.breakdown_add_time("rt_put", time.perf_counter() - queue_put_start_time)
        if pending_since is not None:
            ctx.breakdown_add_time("rt_pending_age", time.perf_counter() - pending_since)
        self._last_algorithm_output_time = time.perf_counter()
        ctx.source_stat_inc(
            "runtime_frames",
            last_runtime_ts=time.perf_counter(),
            last_process_latency=process_latency,
            last_runtime_latency=runtime_latency,
        )
        ctx.breakdown_inc("runtime")

    def _publish_ready_cuda_timing_results(self) -> int:
        if not self._pending_cuda_timing_results:
            return 0
        pending = self._pending_cuda_timing_results
        self._pending_cuda_timing_results = []
        completed = 0
        for runtime_result in pending:
            if _add_cuda_event_timings(self.context, runtime_result):
                completed += 1
            else:
                self._pending_cuda_timing_results.append(runtime_result)
        return completed

    def _publish_ready_pending_items(self) -> int:
        if not self._pending_runtime_items:
            return 0
        if bool(getattr(getattr(self.context, "runtime_q", None), "_d2s_ordered", False)):
            # Media owns every queued source identity. Do not publish a newer
            # completed result over an earlier in-flight frame or trim it away.
            first = self._pending_runtime_items[0]
            if not _cuda_event_ready(getattr(first[0], "cuda_ready_event", None), ctx=self.context):
                return 0
            self._pending_runtime_items.pop(0)
            self._publish_runtime_item(first)
            return 1
        ready_index = None
        for index in range(len(self._pending_runtime_items) - 1, -1, -1):
            pending_result = self._pending_runtime_items[index][0]
            if _cuda_event_ready(getattr(pending_result, "cuda_ready_event", None), ctx=self.context):
                ready_index = index
                break
        if ready_index is None:
            pending_limit = self._pending_depth_limit()
            if len(self._pending_runtime_items) > pending_limit:
                self._pending_runtime_items[:] = self._pending_runtime_items[-pending_limit:]
            return 0
        item = self._pending_runtime_items[ready_index]
        self._pending_runtime_items[:] = self._pending_runtime_items[ready_index + 1:]
        self._publish_runtime_item(item)
        return 1

    def _publish_ready_pending_items_until(self, timeout_s: float) -> int:
        published = self._publish_ready_pending_items()
        if published:
            ctx = self.context
            ctx.source_stat_inc("runtime_pending_cuda_wait")
            ctx.breakdown_inc("runtime_pending_cuda_wait")
            ctx.breakdown_add_time("rt_pending_wait", 0.0)
            return published
        if timeout_s <= 0.0 or not self._pending_runtime_items:
            return published
        ctx = self.context
        wait_start = time.perf_counter()
        deadline = wait_start + timeout_s
        while self._pending_runtime_items and not ctx.shutdown_event.is_set():
            remaining = deadline - time.perf_counter()
            if remaining <= 0.0:
                break
            interval = min(self._pending_cuda_poll_interval_s, remaining)
            ctx.shutdown_event.wait(interval)
            if ctx.shutdown_event.is_set():
                break
            self._pending_cuda_poll_interval_s = min(interval + 0.001, 0.002)
            published = self._publish_ready_pending_items()
            if published:
                ctx.source_stat_inc("runtime_pending_cuda_wait")
                ctx.breakdown_inc("runtime_pending_cuda_wait")
                ctx.breakdown_add_time("rt_pending_wait", time.perf_counter() - wait_start)
                return published
        ctx.breakdown_add_time("rt_pending_wait", time.perf_counter() - wait_start)
        return 0

    def _retain_latest_raw_while_cuda_pending(self) -> None:
        """Leave raw_q populated so CUDA completion can consume it immediately."""
        ctx = self.context
        # raw_q is a latest-frame overwrite queue. Removing its current item
        # here creates an avoidable empty interval: when the CUDA event becomes
        # ready, the runtime has to wait for the following capture tick. Keep
        # the slot occupied instead; the capture producer will atomically
        # replace it with newer content while preserving low-latency semantics.
        ctx.source_stat_inc("runtime_pending_cuda_inflight")
        ctx.breakdown_inc("runtime_pending_cuda_inflight")
        interval = self._pending_cuda_poll_interval_s
        ctx.shutdown_event.wait(interval)
        if not ctx.shutdown_event.is_set():
            self._pending_cuda_poll_interval_s = min(interval + 0.001, 0.002)

    def run(self) -> None:
        ctx = self.context
        on_rocm_device_error = getattr(ctx, "on_rocm_device_error", None)
        while not ctx.shutdown_event.is_set():
            retry_after = float(getattr(self, "_runtime_retry_after", 0.0))
            if retry_after:
                remaining = retry_after - time.perf_counter()
                if remaining > 0.0:
                    time.sleep(min(remaining, 0.25))
                    continue
                self._runtime_retry_after = 0.0
            self._publish_ready_cuda_timing_results()
            ctx.log_source_health()
            native_sck = False
            try:
                diag_stage = _runtime_diag_stage()
                if ctx.shutdown_event.is_set():
                    break
                if ctx.is_hard_idle():
                    self._pending_runtime_items.clear()
                    self._last_cuda_ready_event = None
                    ctx.queue_clear(ctx.raw_q)
                    ctx.queue_clear(ctx.runtime_q)
                    time.sleep(0.1)
                    continue
                if ctx.is_source_paused():
                    self._pending_runtime_items.clear()
                    self._last_cuda_ready_event = None
                    ctx.queue_clear(ctx.raw_q)
                    ctx.queue_clear(ctx.runtime_q)
                    ctx.source_stat_inc("runtime_dropped_paused")
                    time.sleep(0.01)
                    continue
                self._publish_ready_pending_items()
                if len(self._pending_runtime_items) >= self._pending_depth_limit():
                    if self._publish_ready_pending_items_until(_runtime_pending_cuda_wait_s(ctx)):
                        continue
                    self._retain_latest_raw_while_cuda_pending()
                    continue
                scheduler = self._parallel_depth_scheduler
                if (
                    scheduler is not None
                    and len(scheduler.pending) >= self._pending_depth_limit()
                    and not scheduler.pending[0].future.done()
                ):
                    # Same for a depth job still running: a frame taken from
                    # raw_q now has no free slot and would only be discarded.
                    wait_futures((scheduler.pending[0].future,), timeout=0.002)
                    continue

                _apply_latest_settings_snapshot(ctx)

                frame_raw, size, capture_start_time, captured_frame = _unpack_raw_queue_item(
                    ctx.queue_drain_latest(
                        ctx.raw_q,
                        ctx.raw_q.get(timeout=min(ctx.time_sleep, 0.01)),
                    )
                )
                ctx.source_stat_inc("raw_get", last_raw_get_ts=time.perf_counter())
                ctx.breakdown_inc("raw_get")

                if diag_stage == "raw":
                    if not self._logged_drop_only:
                        self._logged_drop_only = True
                        print("[RuntimePipeline] diag_stage=raw: dropping raw frames before GPU work", flush=True)
                    ctx.source_stat_inc("runtime_diag_raw")
                    ctx.breakdown_inc("runtime_diag_raw")
                    continue

                if (
                    len(self._pending_runtime_items) >= self._pending_depth_limit()
                    and not _cuda_event_ready(self._last_cuda_ready_event, ctx=ctx)
                ):
                    ctx.source_stat_inc("runtime_drop_cuda_inflight")
                    ctx.breakdown_inc("runtime_drop_cuda_inflight")
                    continue
                self._last_cuda_ready_event = None

                if ctx.is_source_paused():
                    ctx.queue_clear(ctx.raw_q)
                    ctx.queue_clear(ctx.runtime_q)
                    ctx.source_stat_inc("runtime_dropped_paused")
                    time.sleep(0.01)
                    continue

                loop_start_time = time.perf_counter()

                process_start_time = time.perf_counter()
                render_size = _resolve_pipeline_render_size(
                    size,
                    ctx.render_size_config,
                    ctx.render_size_limit,
                )
                render_size_changed = self._last_render_size is not None and render_size != self._last_render_size
                source_target_key = _source_target_key(captured_frame)
                source_target_changed = (
                    self._has_source_target_key
                    and source_target_key != self._last_source_target_key
                )
                if render_size_changed:
                    _reset_runtime_temporal_state(ctx.stereo_runtime)
                if source_target_changed:
                    _reset_runtime_temporal_state(ctx.stereo_runtime)
                if render_size_changed or source_target_changed:
                    self._clear_media_depth_cache()
                self._last_render_size = render_size
                self._last_source_target_key = source_target_key
                self._has_source_target_key = True
                frame_input = _prepare_frame_input(ctx, captured_frame, frame_raw)
                native_sck = bool(
                    captured_frame is not None
                    and frame_raw is None
                    and getattr(captured_frame, "sck_zero_copy", None) is not None
                    and _native_coreml_capture_enabled(ctx)
                )
                native_media = bool(
                    native_sck
                    and str(getattr(captured_frame, "capture_mode", "") or "")
                    .strip()
                    .casefold()
                    == "video"
                    and getattr(captured_frame, "metadata", {}).get(
                        "media_zero_copy", False
                    )
                )
                if native_media and ctx.run_mode == "OpenXR":
                    raise GPURequiredError(
                        "macOS media requires a Metal-to-Vulkan IOSurface import path for OpenXR; "
                        "CPU frame readback is disabled"
                    )
                if _gpu_capture_input_requires_device_residency(ctx, captured_frame) and not native_sck:
                    input_device = getattr(getattr(frame_input, "device", None), "type", None)
                    if input_device not in {"cuda", "mps"}:
                        raise GPURequiredError(
                            "GPU capture is required, but the capture backend returned "
                            f"{input_device or 'host'} image data"
                        )
                native_ready = False
                if native_sck and callable(
                    getattr(ctx.stereo_runtime, "native_coreml_io_ready", None)
                ):
                    native_preflight_key = (int(render_size[0]), int(render_size[1]))
                    if native_preflight_key != self._native_preflight_size:
                        native_preflight_start = time.perf_counter()
                        self._native_preflight_ready = bool(
                            ctx.stereo_runtime.native_coreml_io_ready(render_size)
                        )
                        ctx.breakdown_add_time(
                            "rt_native_preflight",
                            time.perf_counter() - native_preflight_start,
                        )
                        self._native_preflight_size = native_preflight_key
                    native_ready = self._native_preflight_ready
                if native_sck and not native_ready and not getattr(self, "_native_preflight_logged", False):
                    self._native_preflight_logged = True
                    provider = getattr(ctx.stereo_runtime, "depth_provider", None)
                    info = getattr(provider, "info", None)
                    print(
                        "[RuntimePipeline] native CoreML preflight unavailable: "
                        f"reason={getattr(info, 'native_io_reason', None)!r}",
                        flush=True,
                    )
                if native_sck and (ctx.gpu_required or native_media) and not native_ready:
                    provider = getattr(ctx.stereo_runtime, "depth_provider", None)
                    info = getattr(provider, "info", None)
                    reason = getattr(info, "native_io_reason", None)
                    raise GPURequiredError(
                        str(reason or "ScreenCaptureKit to Metal inference preflight failed")
                    )
                if native_ready:
                    import torch

                    frame_rgb = torch.empty(
                        (1, 3, int(render_size[1]), int(render_size[0])),
                        device="meta",
                        dtype=torch.float32,
                    )
                    setattr(frame_rgb, "_d2s_preprocess_backend", "native_coreml_metal")
                else:
                    if native_sck:
                        if ctx.gpu_required or native_media:
                            raise GPURequiredError(
                                "GPU-native capture requires native CoreML/Metal inference; "
                                "CPU frame readback is disabled"
                            )
                        # Capability preflight failed, so make the explicitly
                        # retained IOSurface available to the existing Python
                        # Core ML path instead of silently producing blanks.
                        frame_input = captured_frame.sck_zero_copy.to_cpu_frame()
                        native_sck = False
                    frame_rgb = ctx.capture_frame_to_rgb(
                        frame_input,
                        render_size,
                        device=ctx.device,
                        use_torch=ctx.use_cudart,
                        output="tensor",
                        original_format=captured_frame.original_format if captured_frame else "",
                        frame_raw_device=captured_frame.frame_raw_device if captured_frame else None,
                        capture_copy_mode=_capture_copy_mode(captured_frame),
                        capture_zero_copy=_capture_zero_copy(captured_frame),
                    )
                frame_device = getattr(getattr(frame_rgb, "device", None), "type", None)
                media_p010_cpu_fallback = bool(
                    captured_frame is not None
                    and str(getattr(captured_frame, "capture_mode", "") or "")
                    .strip()
                    .casefold()
                    == "video"
                    and str(
                        os.environ.get("D2S_MEDIA_P010_CPU", "0") or "0"
                    )
                    .strip()
                    .lower()
                    in {"1", "true", "yes", "on"}
                    and str(getattr(captured_frame, "original_format", "") or "")
                    .strip()
                    .casefold()
                    .startswith("p010le_")
                )
                if (
                    ctx.gpu_required
                    and frame_device not in {"cuda", "mps", "meta"}
                    and not media_p010_cpu_fallback
                ):
                    raise GPURequiredError(
                        f"GPU preprocessing is required, but produced {frame_device or 'host'} data"
                    )
                if not self._logged_rgb_shape and os.environ.get('D2S_DEBUG', '0') in ('1', 'true', 'yes', 'on'):
                    self._logged_rgb_shape = True
                    print(
                        f"[process_runtime_loop] rgb={_rgb_size_text(frame_rgb)}",
                        flush=True,
                    )
                ctx.breakdown_add_time("rt_cap2rgb", time.perf_counter() - process_start_time)
                ctx.set_preprocess_backend(
                    str(getattr(frame_rgb, "_d2s_preprocess_backend", "unknown"))
                )
                if _env_flag("D2S_PREPROCESS_IMAGE_DIAGNOSTIC") and not self._preprocess_diagnostic_saved:
                    now = time.perf_counter()
                    if self._preprocess_diagnostic_first_frame_time is None:
                        self._preprocess_diagnostic_first_frame_time = now
                    try:
                        delay_s = max(
                            0.0,
                            float(os.environ.get("D2S_PREPROCESS_IMAGE_DIAGNOSTIC_DELAY_S", "3.0")),
                        )
                    except (TypeError, ValueError):
                        delay_s = 3.0
                    if now - self._preprocess_diagnostic_first_frame_time >= delay_s:
                        try:
                            output_dir = os.environ.get(
                                "D2S_PREPROCESS_IMAGE_DIAGNOSTIC_DIR",
                                str(Path(__file__).resolve().parents[2] / "artifacts"),
                            )
                            image_path, manifest_path = _save_preprocess_image_diagnostic(
                                frame_rgb,
                                capture_size=size,
                                render_size=render_size,
                                output_dir=output_dir,
                            )
                            comparison_dir = _save_downsample_filter_comparison(
                                frame_raw,
                                capture_size=size,
                                render_size=render_size,
                                output_dir=output_dir,
                            )
                            self._preprocess_diagnostic_saved = True
                            print(
                                "[RuntimePipeline] preprocess image diagnostic saved: "
                                f"image={image_path} manifest={manifest_path} "
                                f"comparison={comparison_dir or 'not_required'}",
                                flush=True,
                            )
                        except Exception as exc:
                            self._preprocess_diagnostic_saved = True
                            print(
                                "[RuntimePipeline] preprocess image diagnostic failed: "
                                f"{type(exc).__name__}: {exc}",
                                flush=True,
                            )
                if diag_stage == "preprocess":
                    ctx.source_stat_inc("runtime_diag_preprocess")
                    ctx.breakdown_inc("runtime_diag_preprocess")
                    continue
                process_latency = process_start_time - capture_start_time
                ctx.thread_latencies["capture"] = process_latency

                if ctx.is_source_paused():
                    ctx.queue_clear(ctx.raw_q)
                    ctx.queue_clear(ctx.runtime_q)
                    ctx.source_stat_inc("runtime_dropped_paused")
                    time.sleep(0.01)
                    continue

                runtime_start_time = time.perf_counter()
                prepare_start_time = time.perf_counter()
                if native_sck:
                    # The native bridge consumes the IOSurface and only needs
                    # the shape placeholder for runtime metadata. Copying a
                    # meta tensor to MPS here would defeat the native path.
                    runtime_rgb = frame_rgb
                else:
                    runtime_rgb = ctx.prepare_rgb_for_stereo_runtime(
                        frame_rgb, device=ctx.device
                    )
                ctx.breakdown_add_time("rt_prepare", time.perf_counter() - prepare_start_time)
                # Native TensorRT may create its engine lazily after the first
                # input shape is known. Re-check here so slot_count=2 can
                # activate the worker pool after that lazy load.
                self._ensure_parallel_depth_scheduler()
                if ctx.run_mode == "OpenXR" and _runtime_motion_gate_enabled(ctx):
                    motion_sample = _motion_sample(runtime_rgb)
                    motion = _motion_score(self._last_runtime_motion_sample, motion_sample)
                    now_for_gate = time.perf_counter()
                    max_fps = _runtime_max_algorithm_fps(ctx)
                    min_interval = 1.0 / max_fps if max_fps > 0.0 else 0.0
                    small_threshold = _runtime_motion_threshold("D2S_RUNTIME_MOTION_SMALL_THRESHOLD", 0.003)
                    force_threshold = _runtime_motion_threshold("D2S_RUNTIME_MOTION_FORCE_THRESHOLD", 0.02)
                    too_soon = min_interval > 0.0 and (now_for_gate - self._last_algorithm_output_time) < min_interval
                    weak_motion = motion is not None and motion < small_threshold
                    strong_motion = motion is not None and motion >= force_threshold
                    if self._last_runtime_motion_sample is not None and (weak_motion or (too_soon and not strong_motion)):
                        ctx.source_stat_inc("runtime_motion_skip")
                        ctx.breakdown_inc("runtime_motion_skip")
                        continue
                    self._last_runtime_motion_sample = motion_sample
                if diag_stage == "prepare":
                    ctx.source_stat_inc("runtime_diag_prepare")
                    ctx.breakdown_inc("runtime_diag_prepare")
                    continue
                if diag_stage == "depth":
                    depth_start_time = time.perf_counter()
                    _run_depth_only(ctx.stereo_runtime, runtime_rgb)
                    ctx.breakdown_add_time("rt_call", time.perf_counter() - depth_start_time)
                    ctx.source_stat_inc("runtime_diag_depth")
                    ctx.breakdown_inc("runtime_diag_depth")
                    continue

                cursor_check_start = time.perf_counter()
                cursor_depth_candidate = self._cursor_depth_reuse_candidate(
                    ctx,
                    captured_frame,
                    frame_rgb,
                    render_size,
                    source_target_key,
                )
                ctx.breakdown_add_time(
                    "rt_cursor_frame_check",
                    time.perf_counter() - cursor_check_start,
                )
                cursor_depth_reused = False
                media_depth_reused = False
                media_depth_age_ms = 0.0
                parallel_frame_id = None
                depth_source_frame_id = None

                # A native Intel capture source may already have produced a
                # DepthProfileResult from the borrowed D3D11 texture. Keep that
                # result attached to the capture frame and bypass the tensor
                # worker pool; the RGB compatibility frame is still used by
                # the existing stereo synthesis path.
                native_depth_profile = None
                if captured_frame is not None:
                    native_depth_profile = captured_frame.metadata.get(
                        "native_depth_profile"
                    )
                # Submit only the depth stage to the bounded worker pool when
                # native capture did not provide a result. The caller then
                # consumes the oldest completed job in order.
                depth_profile = native_depth_profile
                if (
                    depth_profile is None
                    and cursor_depth_candidate is not None
                    and cursor_depth_candidate["reuse"]
                ):
                    cached_profile = self._cursor_depth_profile
                    depth_profile = (
                        replace(
                            cached_profile,
                            preprocess_ms=0.0,
                            model_ms=0.0,
                            postprocess_ms=0.0,
                            cuda_timing_events={},
                        )
                        if is_dataclass(cached_profile)
                        else cached_profile
                    )
                    cursor_depth_reused = depth_profile is not None
                    if cursor_depth_reused:
                        depth_source_frame_id = self._cursor_depth_source_frame_id
                if depth_profile is None and self._parallel_depth_scheduler is not None:
                    scheduler = self._parallel_depth_scheduler
                    self._parallel_recover_if_ready()
                    preroll = _media_presentation_preroll_pending(ctx, captured_frame)
                    if preroll:
                        # The player sends one frame after an open or seek and waits
                        # for it. An older job returned in its place is stale, and
                        # no later frame arrives to push this one out.
                        scheduler.drain()
                    # Collect a finished job before submitting. Submitting first
                    # found the only slot still taken and discarded this frame,
                    # so a fast model delivered every second source frame.
                    job = scheduler.pop_ready()
                    admission_limit = self._pending_depth_limit()
                    if scheduler.can_submit() and len(scheduler.pending) < admission_limit:
                        native_capture = (
                            getattr(captured_frame, "sck_zero_copy", None)
                            if native_sck
                            else None
                        )
                        capture_frame_id = None
                        if native_capture is not None and captured_frame is not None:
                            metadata = getattr(captured_frame, "metadata", None)
                            if isinstance(metadata, dict):
                                capture_frame_id = metadata.get("capture_frame_id")
                        scheduler.submit(
                            runtime_rgb,
                            native_capture=native_capture,
                            capture_frame_id=capture_frame_id,
                            frame_rgb=frame_rgb,
                            frame_raw=frame_raw,
                            size=size,
                            capture_start_time=capture_start_time,
                            captured_frame=captured_frame,
                            render_size=render_size,
                            process_latency=process_latency,
                            source_target_changed=source_target_changed,
                            render_size_changed=render_size_changed,
                        )
                    elif (
                        scheduler.can_submit()
                        and admission_limit < scheduler.effective_limit
                    ):
                        ctx.source_stat_inc("runtime_presenter_backpressure")
                        ctx.breakdown_inc("runtime_presenter_backpressure")
                    scheduler.trim(self._pending_depth_limit())
                    if job is None:
                        job = scheduler.pop_ready(block=preroll)
                    if job is None:
                        media_reuse = self._media_depth_reuse_candidate(
                            ctx,
                            captured_frame,
                            frame_rgb,
                            render_size,
                            source_target_key,
                        )
                        if media_reuse is None:
                            ctx.source_stat_inc(
                                "runtime_parallel_pending",
                                pending_depth=len(scheduler.pending),
                            )
                            ctx.breakdown_inc("runtime_parallel_pending")
                            continue
                        (
                            depth_profile,
                            depth_source_frame_id,
                            media_depth_age_s,
                        ) = media_reuse
                        media_depth_reused = True
                        media_depth_age_ms = media_depth_age_s * 1000.0
                        if not self._media_depth_reuse_logged:
                            self._media_depth_reuse_logged = True
                            print(
                                "[RuntimePipeline] media depth reuse active: "
                                f"age={media_depth_age_ms:.1f}ms "
                                f"max={self._media_depth_reuse_max_age_s() * 1000.0:.0f}ms",
                                flush=True,
                            )
                        ctx.source_stat_inc("runtime_media_depth_reused")
                        ctx.breakdown_inc("runtime_media_depth_reused")
                    else:
                        frame_rgb = job.frame_rgb
                        frame_raw = job.frame_raw
                        size = job.size
                        capture_start_time = job.capture_start_time
                        captured_frame = job.captured_frame
                        render_size = job.render_size
                        process_latency = job.process_latency
                        source_target_changed = job.source_target_changed
                        render_size_changed = job.render_size_changed
                        source_target_key = _source_target_key(job.captured_frame)
                        runtime_rgb = job.runtime_rgb
                        depth_profile = job.depth_profile
                        if float(getattr(depth_profile, "slot_wait_ms", 0.0)) >= self._parallel_slot_wait_backoff_ms():
                            self._parallel_reduce_for_pressure("tensorrt_slot_wait")
                        ctx.source_stat_inc("runtime_parallel_processed")
                        ctx.source_stat_inc(
                            "runtime_parallel_reorder_wait", frame_reorder_wait=0
                        )
                        parallel_frame_id = job.frame_id
                    if not cursor_depth_reused:
                        cursor_depth_candidate = self._cursor_depth_reuse_candidate(
                            ctx,
                            captured_frame,
                            frame_rgb,
                            render_size,
                            _source_target_key(captured_frame),
                            allow_reuse=False,
                        )
                else:
                    parallel_frame_id = None
                    # Single-slot backends (for example MIGraphX or an
                    # ungraphable provider) still need player-like temporal
                    # depth reuse. Keep the RGB frame moving while the next
                    # depth profile is being computed.
                    if depth_profile is None:
                        media_reuse = self._media_depth_reuse_candidate(
                            ctx,
                            captured_frame,
                            frame_rgb,
                            render_size,
                            source_target_key,
                        )
                        if media_reuse is not None:
                            (
                                depth_profile,
                                depth_source_frame_id,
                                media_depth_age_s,
                            ) = media_reuse
                            media_depth_reused = True
                            media_depth_age_ms = media_depth_age_s * 1000.0
                            if not self._media_depth_reuse_logged:
                                self._media_depth_reuse_logged = True
                                print(
                                    "[RuntimePipeline] media depth reuse active: "
                                    f"age={media_depth_age_ms:.1f}ms "
                                    f"max={self._media_depth_reuse_max_age_s() * 1000.0:.0f}ms",
                                    flush=True,
                                )
                            ctx.source_stat_inc("runtime_media_depth_reused")
                            ctx.breakdown_inc("runtime_media_depth_reused")
                ctx.log_stereo_runtime_mode_once()
                ctx.apply_stereo_hot_reload_if_needed()
                _apply_latest_settings_snapshot(ctx)
                if cursor_depth_candidate is not None:
                    current_cache_key = self._build_cursor_depth_cache_key(
                        ctx,
                        captured_frame,
                        frame_rgb,
                        render_size,
                        _source_target_key(captured_frame),
                    )
                    if cursor_depth_reused and current_cache_key != cursor_depth_candidate["cache_key"]:
                        cursor_depth_reused = False
                        depth_profile = None
                        depth_source_frame_id = None
                    cursor_depth_candidate["cache_key"] = current_cache_key
                openxr_full_synthesis = ctx.run_mode == "OpenXR" and _openxr_full_synthesis_enabled(ctx)
                _enable_openxr_depth_cuda_graph_if_needed(
                    ctx, openxr_full_synthesis, captured_frame
                )
                runtime_call_start_time = time.perf_counter()
                if ctx.run_mode == "OpenXR":
                    original_stereo_config = None
                    openxr_config = ctx.current_openxr_render_config()
                    if openxr_full_synthesis:
                        original_stereo_config = getattr(ctx.stereo_runtime, "stereo_config", None)
                        realtime_config = _openxr_realtime_synthesis_config(original_stereo_config)
                        if realtime_config is not original_stereo_config:
                            ctx.stereo_runtime.stereo_config = realtime_config
                        if openxr_config is not None and is_dataclass(openxr_config):
                            openxr_config = replace(
                                openxr_config,
                                output_mode="full_synthesis_eyes",
                            )
                    try:
                        # Keep the Vulkan request attached to the runtime
                        # result so the Presenter can dispatch directly into
                        # its own external images and semaphores.
                        runtime_result = ctx.stereo_runtime.process_openxr_frame(
                            runtime_rgb,
                            openxr_config,
                            depth_profile=depth_profile,
                            capture_frame_id=(
                                captured_frame.metadata.get("capture_frame_id")
                                if captured_frame is not None
                                and isinstance(captured_frame.metadata, dict)
                                else None
                            ),
                            depth_frame_id=depth_source_frame_id,
                        )
                    finally:
                        if original_stereo_config is not None:
                            ctx.stereo_runtime.stereo_config = original_stereo_config
                else:
                    native_capture = getattr(captured_frame, "sck_zero_copy", None)
                    try:
                        runtime_result = ctx.stereo_runtime.process_rgb_frame(
                            runtime_rgb,
                            skip_sbs_output=False,
                            depth_profile=depth_profile,
                            pixel_buffer=native_capture,
                            capture_frame_id=(
                                captured_frame.metadata.get("capture_frame_id")
                                if captured_frame is not None
                                and isinstance(captured_frame.metadata, dict)
                                else None
                            ),
                            depth_frame_id=depth_source_frame_id,
                        )
                    except Exception as exc:
                        if not native_sck or native_capture is None:
                            raise
                        if type(exc).__name__ == "NativeCoreMLBusy":
                            # Backpressure, not a failure: the outer handler
                            # drops this capture while the sink drains a slot.
                            raise
                        if ctx.gpu_required or native_media:
                            native_capture.release()
                            raise GPURequiredError(
                                f"native Metal processing failed: {type(exc).__name__}: {exc}"
                            ) from exc
                        # Native capability can change after a successful
                        # preflight (driver/resource pressure). Materialize
                        # this retained frame once, release its native lease,
                        # and retry through the existing Python Core ML path.
                        frame_raw = native_capture.to_cpu_frame()
                        native_capture.release()
                        frame_rgb = ctx.capture_frame_to_rgb(
                            frame_raw,
                            render_size,
                            device=ctx.device,
                            use_torch=ctx.use_cudart,
                            output="tensor",
                            frame_raw_device="cpu",
                            capture_copy_mode="cpu_fallback",
                            capture_zero_copy=False,
                        )
                        runtime_rgb = ctx.prepare_rgb_for_stereo_runtime(
                            frame_rgb, device=ctx.device
                        )
                        native_sck = False
                        runtime_result = ctx.stereo_runtime.process_rgb_frame(
                            runtime_rgb,
                            skip_sbs_output=False,
                            depth_profile=None,
                            pixel_buffer=None,
                            capture_frame_id=(
                                captured_frame.metadata.get("capture_frame_id")
                                if captured_frame is not None
                                and isinstance(captured_frame.metadata, dict)
                                else None
                            ),
                            depth_frame_id=depth_source_frame_id,
                        )
                ctx.breakdown_add_time("rt_call", time.perf_counter() - runtime_call_start_time)
                if ctx.gpu_required:
                    output_device = getattr(_runtime_output_device(runtime_result), "type", None)
                    native_output = any(
                        getattr(runtime_result, name, None) is not None
                        for name in (
                            "native_stream_frame",
                            "viewer_native",
                            "native_resource_handle",
                            "native_final_sbs_surface",
                            "vulkan_compute_request",
                        )
                    )
                    if output_device not in {"cuda", "mps", "meta"} and not native_output:
                        raise GPURequiredError(
                            f"GPU stereo synthesis is required, but produced {output_device or 'host'} output"
                        )
                cache_profile = depth_profile or getattr(runtime_result, "depth_profile", None)
                if cache_profile is None:
                    self._clear_cursor_depth_cache()
                if self._is_video_media_frame(captured_frame):
                    self._commit_media_depth_cache(
                        ctx,
                        captured_frame,
                        frame_rgb,
                        render_size,
                        source_target_key,
                        runtime_result,
                        reused=media_depth_reused,
                        depth_profile=cache_profile,
                    )
                else:
                    self._clear_media_depth_cache()
                    self._media_depth_cache_reason = "fresh_only"
                if cache_profile is not None and cursor_depth_candidate is not None:
                    if cursor_depth_reused:
                        ctx.source_stat_inc("runtime_cursor_depth_reused")
                        ctx.breakdown_inc("runtime_cursor_depth_reused")
                    self._commit_cursor_depth_candidate(
                        cursor_depth_candidate,
                        runtime_result,
                        reused=cursor_depth_reused,
                    )
                depth_provider_info = getattr(
                    getattr(ctx.stereo_runtime, "depth_provider", None), "info", None
                )
                depth_backend = (
                    getattr(depth_provider_info, "execution_provider", None)
                    or getattr(depth_provider_info, "depth_backend", None)
                )
                _attach_pipeline_debug(
                    runtime_result,
                    capture_size=size,
                    render_size=render_size,
                    run_mode=ctx.run_mode,
                    render_size_config=ctx.render_size_config,
                    application_runtime_target=ctx.application_runtime_target,
                    output_transport=ctx.output_transport,
                    gpu_required=ctx.gpu_required,
                    depth_backend=depth_backend,
                )
                debug_info = getattr(runtime_result, "debug_info", None)
                if isinstance(debug_info, dict):
                    debug_info["parallel_inference_enabled"] = int(
                        _runtime_pending_depth_limit(ctx) > 1
                    )
                    debug_info["parallel_inference_pending_limit"] = int(
                        self._pending_depth_limit()
                    )
                    debug_info["parallel_inference_workers"] = int(
                        getattr(self._parallel_depth_scheduler, "worker_count", 0)
                    )
                    debug_info["media_depth_prefetch"] = int(
                        _runtime_media_playback_mode(ctx)
                        and self._parallel_depth_scheduler is not None
                    )
                    debug_info["media_depth_reused"] = int(media_depth_reused)
                    debug_info["media_depth_age_ms"] = float(media_depth_age_ms)
                    debug_info["media_depth_cache_reason"] = str(
                        self._media_depth_cache_reason
                    )
                    if self._parallel_depth_scheduler is not None:
                        debug_info["parallel_inference_effective_workers"] = int(
                            self._parallel_depth_scheduler.effective_limit
                        )
                        debug_info["parallel_inference_backoff"] = int(
                            self._parallel_depth_scheduler.effective_limit
                            < self._parallel_depth_scheduler.worker_count
                        )
                        debug_info["parallel_inference_adaptive_backoff"] = int(
                            _runtime_parallel_adaptive_backoff_enabled(ctx)
                        )
                        debug_info["parallel_inference_presenter_backpressure"] = int(
                            self._presenter_backpressure_active
                        )
                        debug_info["parallel_inference_frame_id"] = parallel_frame_id
                        debug_info["parallel_inference_pending"] = int(
                            len(self._parallel_depth_scheduler.pending)
                        )
                        debug_info["parallel_inference_dropped"] = int(
                            self._parallel_depth_scheduler.dropped
                        )
                    if render_size_changed:
                        _append_temporal_reset_reason(debug_info, "render_size_changed")
                    if source_target_changed:
                        _append_temporal_reset_reason(debug_info, "source_target_changed")
                    if ctx.application_runtime_target:
                        debug_info["application_runtime_target"] = ctx.application_runtime_target
                    if ctx.output_transport:
                        debug_info["output_transport"] = ctx.output_transport
                _attach_capture_debug(
                    runtime_result,
                    captured_frame,
                    frame_rgb,
                    depth_source_frame_id=depth_source_frame_id,
                    depth_reused_cursor_only=cursor_depth_reused,
                )
                if isinstance(debug_info, dict) and captured_frame is not None:
                    native_profile = captured_frame.metadata.get("native_depth_profile")
                    if native_profile is not None:
                        native_debug = getattr(native_profile, "cuda_timing_events", None)
                        if not isinstance(native_debug, dict):
                            native_debug = getattr(native_profile, "debug", {})
                        debug_info["native_depth_inference"] = 1
                        debug_info["native_depth_backend"] = captured_frame.metadata.get(
                            "native_depth_backend", "openvino_d3d11_remote"
                        )
                        if isinstance(native_debug, dict):
                            debug_info["native_depth_capture_gpu"] = int(
                                bool(native_debug.get("capture_gpu", True))
                            )
                            debug_info["native_depth_gpu_to_cpu"] = int(
                                bool(native_debug.get("gpu_to_cpu", True))
                            )
                            debug_info["native_depth_input_zero_copy"] = int(
                                bool(native_debug.get("input_zero_copy", False))
                            )
                            debug_info["native_depth_input_gpu_to_cpu"] = int(
                                bool(native_debug.get("input_gpu_to_cpu", True))
                            )
                            debug_info["native_depth_output_device"] = str(
                                native_debug.get("output_device", "cpu")
                            )
                            debug_info["native_depth_output_gpu_to_cpu"] = int(
                                bool(native_debug.get("output_gpu_to_cpu", True))
                            )
                            debug_info["native_depth_zero_copy"] = int(
                                bool(native_debug.get("zero_copy", False))
                            )
                self._emit_backend_status_once(debug_info)
                ctx.log_fast_plus_fused_runtime_state(runtime_result)
                if runtime_result.depth is None:
                    ctx.queue_clear(ctx.runtime_q)
                    ctx.source_stat_inc("runtime_none")
                    continue
                ctx.warmup_stereo_once_for_frame(runtime_rgb)
                if diag_stage == "runtime_sync" or _runtime_sync_after_frame_enabled(ctx):
                    sync_start_time = time.perf_counter()
                    _synchronize_runtime_device(runtime_rgb)
                    ctx.breakdown_add_time("rt_sync", time.perf_counter() - sync_start_time)
                    ctx.source_stat_inc("runtime_gpu_sync")
                if diag_stage in {"runtime", "runtime_sync"}:
                    ctx.source_stat_inc("runtime_diag_runtime")
                    ctx.breakdown_inc("runtime_diag_runtime")
                    continue
                runtime_result = _attach_cuda_ready_event(
                    runtime_result, native_hip=on_rocm_device_error is not None
                )
                self._last_cuda_ready_event = getattr(runtime_result, "cuda_ready_event", None)
                runtime_latency = time.perf_counter() - runtime_start_time
                ctx.thread_latencies["resize"] = process_latency
                ctx.thread_latencies["runtime"] = runtime_latency
                debug_info = getattr(runtime_result, "debug_info", None)
                if isinstance(debug_info, dict):
                    runtime_ready_at = time.perf_counter()
                    debug_info["capture_poll_started_at"] = float(capture_start_time)
                    debug_info["capture_to_runtime_ready_ms"] = max(
                        0.0, (runtime_ready_at - capture_start_time) * 1000.0
                    )
                    debug_info["capture_to_runtime_start_ms"] = max(
                        0.0, process_latency * 1000.0
                    )
                    debug_info["runtime_execution_ms"] = max(
                        0.0, runtime_latency * 1000.0
                    )
                    debug_info["runtime_ready_at"] = runtime_ready_at
                    metadata = getattr(captured_frame, "metadata", None)
                    sck_callback_time = metadata.get("sck_callback_time") if isinstance(metadata, dict) else None
                    sck_presentation_time = metadata.get("sck_presentation_time") if isinstance(metadata, dict) else None
                    if sck_presentation_time is not None:
                        try:
                            debug_info["sck_presentation_time"] = float(sck_presentation_time)
                        except (TypeError, ValueError):
                            pass
                    if sck_callback_time is not None:
                        try:
                            sck_callback_time = float(sck_callback_time)
                            debug_info["sck_callback_time"] = sck_callback_time
                            debug_info["capture_wait_ms"] = max(
                                0.0,
                                (sck_callback_time - capture_start_time) * 1000.0,
                            )
                            debug_info["sck_callback_to_runtime_ms"] = max(
                                0.0,
                                (runtime_ready_at - sck_callback_time) * 1000.0,
                            )
                        except (TypeError, ValueError):
                            pass

                if not _cuda_event_ready(self._last_cuda_ready_event, ctx=ctx):
                    self._pending_runtime_items.append(
                        (runtime_result, capture_start_time, process_latency, runtime_latency, time.perf_counter())
                    )
                    pending_limit = self._pending_depth_limit()
                    if len(self._pending_runtime_items) > pending_limit:
                        self._pending_runtime_items[:] = self._pending_runtime_items[-pending_limit:]
                    ctx.breakdown_inc("runtime_pending_cuda")
                    ctx.source_stat_inc("runtime_pending_cuda")
                    ctx.breakdown_add_time("rt_loop", time.perf_counter() - loop_start_time)
                    continue

                self._publish_runtime_item(
                    (runtime_result, capture_start_time, process_latency, runtime_latency, None)
                )
                self._consecutive_runtime_errors = 0
                ctx.breakdown_add_time("rt_loop", time.perf_counter() - loop_start_time)

            except queue.Empty:
                ctx.source_stat_inc("raw_queue_empty")
                continue
            except (RuntimeSettingsPipelineRebuildRequired, RuntimeSettingsRestartRequired) as exc:
                ctx.source_stat_inc(
                    "settings_restart_required",
                    last_settings_version=int(exc.snapshot.version),
                    last_error=str(exc),
                )
                print(f"[process_runtime_loop] Settings require a controlled restart: {exc}", flush=True)
                ctx.shutdown_event.set()
                break
            except Exception as exc:
                if on_rocm_device_error is not None and on_rocm_device_error(exc):
                    ctx.source_stat_inc("runtime_fatal_errors")
                    ctx.shutdown_event.set()
                    break
                if native_sck and type(exc).__name__ == "NativeCoreMLBusy":
                    # The native ring is deliberately bounded. Drop this
                    # stale capture while the presenter drains an older
                    # native result; never materialize a CPU color frame just
                    # to recover from transient native backpressure.
                    native_capture = getattr(
                        locals().get("captured_frame"), "sck_zero_copy", None
                    )
                    if native_capture is not None:
                        try:
                            native_capture.release()
                        except Exception:
                            pass
                    ctx.breakdown_inc("native_io_busy")
                    ctx.source_stat_inc("native_io_busy")
                    continue
                if os.environ.get("D2S_TRACEBACK") == "1":
                    traceback.print_exc()
                self._consecutive_runtime_errors += 1
                fatal_error = isinstance(exc, GPURequiredError) or _is_fatal_runtime_preparation_error(exc)
                ctx.source_stat_inc(
                    "runtime_errors",
                    last_error=f"process_runtime_loop {type(exc).__name__}: {exc}",
                )
                ctx.source_stat_inc("runtime_inference_failures")
                ctx.breakdown_inc("runtime_inference_failures")
                network_retry_deferred = self._defer_model_network_retry(exc)
                if not network_retry_deferred:
                    self._rebuild_after_consecutive_failures()
                if fatal_error:
                    ctx.source_stat_inc("runtime_fatal_errors")
                    print(f"[process_runtime_loop] Fatal: {type(exc).__name__}: {exc}", flush=True)
                    try:
                        ctx.shutdown_event.set()
                    except Exception:
                        pass
                    break
                print(f"[process_runtime_loop] Error: {type(exc).__name__}: {exc}", flush=True)
                if not network_retry_deferred:
                    time.sleep(0.05)
                continue
        if self._parallel_depth_scheduler is not None:
            self._parallel_depth_scheduler.close()
            self._parallel_depth_scheduler = None
