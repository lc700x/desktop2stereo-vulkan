import json
import queue
import sys as sys_module
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import stereo_runtime.pipeline as pipeline_module
from capture.types import CapturedFrame
from path_config import APP_ROOT
from stereo_runtime.pipeline import (
    RuntimePipelineLoop,
    _attach_capture_debug,
    _attach_pipeline_debug,
    _cuda_event_ready,
    _cursor_only_rgb_change,
    _enable_openxr_depth_cuda_graph_if_needed,
    _gpu_capture_input_requires_device_residency,
    _media_presentation_preroll_pending,
    _motion_sample,
    _motion_score,
    _native_coreml_capture_enabled,
    _ParallelDepthScheduler,
    _prepare_frame_input,
    _prewarm_gpu_runtime_before_capture,
    _resolve_pipeline_render_size,
    _runtime_media_depth_prefetch_enabled,
    _runtime_motion_gate_enabled,
    _runtime_output_device,
    _runtime_parallel_adaptive_backoff_enabled,
    _runtime_pending_depth_limit,
    _runtime_presenter_backpressure_enabled,
    _save_downsample_filter_comparison,
    _save_preprocess_image_diagnostic,
    _unpack_raw_queue_item,
)
from stereo_runtime.render_size import (
    RenderSizeConfig,
    processing_size_limit_for_display,
)


def test_pipeline_uses_captured_dimensions_when_render_scale_is_4k():
    captured = CapturedFrame(
        frame=np.zeros((1200, 1920, 3), dtype=np.uint8),
        target_height=2160,
        timestamp=1.0,
        capture_size=(1920, 1200),
    )
    _frame, source_size, _timestamp, _captured = _unpack_raw_queue_item(captured)
    config = RenderSizeConfig(scale_factor="4K / 100%")

    assert source_size == (1920, 1200)
    assert _resolve_pipeline_render_size(source_size, config) == (1920, 1200)


@pytest.mark.parametrize("capture_mode", ["Video", "Image"])
def test_gpu_required_allows_host_media_input_for_gpu_preprocessing(capture_mode):
    captured = CapturedFrame(
        frame=np.zeros((2, 2, 3), dtype=np.uint8),
        target_height=2,
        timestamp=1.0,
        capture_mode=capture_mode,
    )

    assert not _gpu_capture_input_requires_device_residency(
        SimpleNamespace(gpu_required=True), captured
    )
    assert _gpu_capture_input_requires_device_residency(
        SimpleNamespace(gpu_required=True),
        CapturedFrame(frame=captured.frame, target_height=2, timestamp=1.0, capture_mode="Monitor"),
    )


def test_media_presentation_preroll_wait_is_limited_to_pending_video_frames():
    captured = SimpleNamespace(
        metadata={"media_presentation_clock_pending": True},
    )

    assert _media_presentation_preroll_pending(
        SimpleNamespace(capture_mode="File"), captured
    )
    assert not _media_presentation_preroll_pending(
        SimpleNamespace(capture_mode="Window"), captured
    )
    assert not _media_presentation_preroll_pending(
        SimpleNamespace(capture_mode="File"),
        SimpleNamespace(metadata={"media_presentation_clock_pending": False}),
    )


def test_parallel_depth_scheduler_can_wait_for_the_current_preroll_job():
    class Future:
        def __init__(self):
            self.ready = threading.Event()

        def done(self):
            return self.ready.is_set()

        def result(self):
            assert self.ready.wait(timeout=1.0)
            return "depth-profile"

    scheduler = object.__new__(_ParallelDepthScheduler)
    scheduler.pending = [SimpleNamespace(future=Future(), depth_profile=None)]
    job = scheduler.pending[0]
    worker = threading.Thread(target=lambda: (time.sleep(0.02), job.future.ready.set()))
    worker.start()
    try:
        assert scheduler.pop_ready(block=True) is job
        assert job.depth_profile == "depth-profile"
        assert scheduler.pending == []
    finally:
        worker.join(timeout=1.0)


def test_parallel_depth_scheduler_drain_discards_jobs_from_before_a_seek():
    class Future:
        def done(self):
            return False

        def result(self):
            return "depth-profile"

    scheduler = object.__new__(_ParallelDepthScheduler)
    scheduler.pending = [SimpleNamespace(future=Future(), depth_profile=None) for _ in range(2)]

    scheduler.drain()

    assert scheduler.pending == []


def test_parallel_depth_scheduler_waits_for_native_workers_on_close():
    calls = []

    class Executor:
        def shutdown(self, *, wait, cancel_futures):
            calls.append((wait, cancel_futures))

    scheduler = object.__new__(_ParallelDepthScheduler)
    scheduler.executor = Executor()

    scheduler.close()

    assert calls == [(True, True)]


def test_media_depth_reuse_requires_exact_media_identity_by_default():
    import time

    loop = object.__new__(RuntimePipelineLoop)
    loop._media_depth_profile = object()
    loop._media_depth_source_frame_id = 11
    loop._media_depth_cached_at = time.perf_counter()
    frame_rgb = SimpleNamespace(device="cuda:0")
    runtime = SimpleNamespace(
        active_settings_version=3,
        depth_config=SimpleNamespace(model_name="depth", resolution=518, backend="tensorrt"),
        config=SimpleNamespace(depth_model="depth", depth_resolution=518, backend="tensorrt"),
    )
    ctx = SimpleNamespace(stereo_runtime=runtime, run_mode="OpenXR")
    captured = CapturedFrame(
        frame=np.zeros((2, 2, 3), dtype=np.uint8),
        target_height=2,
        timestamp=1.0,
        capture_mode="Video",
        metadata={
            "capture_frame_id": 11,
            "media_generation": 4,
            "source_frame_index": 100,
            "source_pts": 4.0,
        },
    )
    target_key = ("captured", "Video", 0, "", (("media_generation", "4"),))
    loop._media_depth_identity = loop._exact_video_frame_identity(captured)
    loop._media_depth_cache_key = (
        loop._build_cursor_depth_cache_key(
            ctx, captured, frame_rgb, (2, 2), target_key
        ),
        loop._media_depth_identity,
    )

    reuse = loop._media_depth_reuse_candidate(
        ctx, captured, frame_rgb, (2, 2), target_key
    )
    assert reuse is not None
    assert reuse[0] is loop._media_depth_profile
    assert reuse[1] == 11
    assert loop._media_depth_cache_reason == "exact_match"

    next_source_frame = CapturedFrame(
        frame=np.ones((2, 2, 3), dtype=np.uint8),
        target_height=2,
        timestamp=1.0,
        capture_mode="Video",
        metadata={
            "capture_frame_id": 12,
            "media_generation": 4,
            "source_frame_index": 101,
            "source_pts": 4.033333,
        },
    )
    assert loop._media_depth_reuse_candidate(
        ctx, next_source_frame, frame_rgb, (2, 2), target_key
    ) is None
    assert loop._media_depth_profile is None
    assert loop._media_depth_cache_reason == "identity_mismatch"


def test_media_depth_temporal_reuse_is_explicit_opt_in(monkeypatch):
    ctx = SimpleNamespace(run_mode="OpenXR")
    monkeypatch.delenv("D2S_MEDIA_DEPTH_TEMPORAL_REUSE", raising=False)
    assert not RuntimePipelineLoop._media_depth_temporal_reuse_enabled(ctx)
    monkeypatch.setenv("D2S_MEDIA_DEPTH_TEMPORAL_REUSE", "1")
    assert RuntimePipelineLoop._media_depth_temporal_reuse_enabled(ctx)


def test_media_depth_reuse_is_disabled_for_media_frames():
    loop = object.__new__(RuntimePipelineLoop)
    loop._media_depth_profile = object()
    loop._media_depth_source_frame_id = 11
    loop._media_depth_cached_at = time.perf_counter()
    frame_rgb = SimpleNamespace(device="cuda:0")
    runtime = SimpleNamespace(
        active_settings_version=3,
        depth_config=SimpleNamespace(model_name="depth", resolution=518, backend="tensorrt"),
        config=SimpleNamespace(
            depth_model="depth",
            depth_resolution=518,
            backend="tensorrt",
        ),
    )
    ctx = SimpleNamespace(
        stereo_runtime=runtime,
        run_mode="OpenXR",
        media_depth_reuse_disabled=True,
    )
    first = CapturedFrame(
        frame=np.zeros((2, 2, 3), dtype=np.uint8),
        target_height=2,
        timestamp=1.0,
        capture_mode="Video",
        metadata={"capture_frame_id": 11, "media_generation": 4,
                  "source_frame_index": 100, "source_pts": 4.0},
    )
    target_key = ("captured", "Video", 0, "", (("media_generation", "4"),))
    loop._media_depth_identity = loop._exact_video_frame_identity(first)
    loop._media_depth_cache_key = (
        loop._build_cursor_depth_cache_key(ctx, first, frame_rgb, (2, 2), target_key),
        loop._media_depth_identity,
    )
    second = CapturedFrame(
        frame=np.ones((2, 2, 3), dtype=np.uint8),
        target_height=2,
        timestamp=1.0,
        capture_mode="Video",
        metadata={"capture_frame_id": 12, "media_generation": 4,
                  "source_frame_index": 101, "source_pts": 4.033333},
    )

    assert loop._media_depth_reuse_candidate(
        ctx, second, frame_rgb, (2, 2), target_key
    ) is None
    assert loop._media_depth_cache_reason == "fresh_only"



def test_media_depth_reuse_default_age_tolerates_low_rate_depth_updates(monkeypatch):
    monkeypatch.delenv("D2S_MEDIA_DEPTH_REUSE_MAX_AGE_MS", raising=False)
    assert RuntimePipelineLoop._media_depth_reuse_max_age_s() == pytest.approx(0.5)


def test_media_depth_reuse_rejects_changed_or_ambiguous_frames():
    loop = object.__new__(RuntimePipelineLoop)
    loop._media_depth_profile = object()
    loop._media_depth_cached_at = time.perf_counter()
    frame_rgb = SimpleNamespace(device="cuda:0")
    runtime = SimpleNamespace(
        active_settings_version=1,
        depth_config=SimpleNamespace(model_name="depth", resolution=518, backend="tensorrt"),
        config=SimpleNamespace(depth_model="depth", depth_resolution=518, backend="tensorrt"),
    )
    ctx = SimpleNamespace(stereo_runtime=runtime)
    base_metadata = {
        "capture_frame_id": 20,
        "media_generation": 2,
        "source_frame_index": 9,
        "source_pts": 1.5,
    }
    captured = CapturedFrame(
        frame=np.zeros((2, 2, 3), dtype=np.uint8),
        target_height=2,
        timestamp=1.0,
        capture_mode="Video",
        metadata=base_metadata,
    )
    target_key = pipeline_module._source_target_key(captured)
    identity = loop._exact_video_frame_identity(captured)
    loop._media_depth_identity = identity
    loop._media_depth_cache_key = (
        loop._build_cursor_depth_cache_key(
            ctx, captured, frame_rgb, (2, 2), target_key
        ),
        identity,
    )

    changed_content = CapturedFrame(
        frame=np.ones((2, 2, 3), dtype=np.uint8),
        target_height=2,
        timestamp=1.0,
        capture_mode="Video",
        metadata={
            **base_metadata,
            "capture_frame_id": 21,
            "source_frame_index": 10,
            "source_pts": 1.533333,
        },
    )
    changed_key = pipeline_module._source_target_key(changed_content)
    assert loop._media_depth_reuse_candidate(
        ctx, changed_content, frame_rgb, (2, 2), changed_key
    ) is None
    assert loop._media_depth_cache_reason == "identity_mismatch"


def test_media_depth_cache_accepts_profile_when_packed_result_has_no_depth():
    import time

    loop = object.__new__(RuntimePipelineLoop)
    frame_rgb = SimpleNamespace(device="cuda:0")
    runtime = SimpleNamespace(
        active_settings_version=7,
        depth_config=SimpleNamespace(model_name="depth", resolution=518, backend="migraphx"),
        config=SimpleNamespace(depth_model="depth", depth_resolution=518, backend="migraphx"),
    )
    ctx = SimpleNamespace(stereo_runtime=runtime, run_mode="Local Viewer")
    captured = CapturedFrame(
        frame=np.zeros((2, 2, 3), dtype=np.uint8),
        target_height=2,
        timestamp=1.0,
        capture_mode="Video",
        metadata={
            "capture_frame_id": 40,
            "media_generation": 8,
            "source_frame_index": 12,
            "source_pts": 0.5,
        },
    )
    target_key = pipeline_module._source_target_key(captured)
    profile = object()

    loop._commit_media_depth_cache(
        ctx,
        captured,
        frame_rgb,
        (2, 2),
        target_key,
        SimpleNamespace(depth=None, depth_profile=None),
        reused=False,
        depth_profile=profile,
    )

    assert loop._media_depth_profile is profile
    assert loop._media_depth_cached_at > 0.0

    ambiguous = CapturedFrame(
        frame=captured.frame,
        target_height=2,
        timestamp=1.0,
        capture_mode="Video",
        metadata={"capture_frame_id": 22, "media_generation": 2},
    )
    assert loop._media_depth_reuse_candidate(
        ctx,
        ambiguous,
        frame_rgb,
        (2, 2),
        pipeline_module._source_target_key(ambiguous),
    ) is None
    assert loop._media_depth_cache_reason == "missing_identity"


def test_attach_capture_debug_marks_depth_complete_for_current_frame():
    result = SimpleNamespace(
        depth=np.zeros((2, 2), dtype=np.float32),
        depth_finite=True,
        debug_info={},
        timing={"depth_nonfinite_count": 0},
    )
    captured = CapturedFrame(
        frame=np.zeros((2, 2, 3), dtype=np.uint8),
        target_height=2,
        timestamp=1.0,
        metadata={
            "capture_frame_id": 42,
            "media_generation": 3,
            "source_frame_index": 17,
            "source_pts": 2.5,
            "media_terminal_partial": True,
            "media_presentation_deadline": 100.25,
            "gpu_to_cpu": True,
            "gpu_copy_count": 2,
        },
    )

    _attach_capture_debug(result, captured, SimpleNamespace())

    assert result.capture_frame_id == 42
    assert result.depth_frame_id == 42
    assert result.depth_age_frames == 0
    assert result.capture_timestamp == 1.0
    assert result.depth_complete is True
    assert result.debug_info["depth_finite"] == 1
    assert result.debug_info["depth_nonfinite_count"] == 0
    assert result.debug_info["depth_age_frames"] == 0
    assert result.debug_info["raw_image_cpu_readbacks"] == 1
    assert result.debug_info["capture_gpu_copy_count"] == 2
    assert result.debug_info["capture_to_runtime_ready_ms"] > 0
    assert result.debug_info["media_generation"] == 3
    assert result.debug_info["source_frame_index"] == 17
    assert result.debug_info["source_pts"] == 2.5
    assert result.debug_info["media_terminal_partial"] is True
    assert result.debug_info["media_presentation_deadline"] == 100.25


def test_attach_capture_debug_keeps_cursor_reused_depth_source_frame_id():
    result = SimpleNamespace(
        depth=np.zeros((2, 2), dtype=np.float32),
        depth_finite=True,
        debug_info={},
        timing={"depth_nonfinite_count": 0},
    )
    captured = CapturedFrame(
        frame=np.zeros((2, 2, 3), dtype=np.uint8),
        target_height=2,
        timestamp=1.0,
        metadata={"capture_frame_id": 42},
    )

    _attach_capture_debug(
        result,
        captured,
        SimpleNamespace(),
        depth_source_frame_id=41,
        depth_reused_cursor_only=True,
    )

    assert result.capture_frame_id == 42
    assert result.depth_frame_id == 41
    assert result.depth_age_frames == 1
    assert result.debug_info["capture_frame_id"] == 42
    assert result.debug_info["depth_frame_id"] == 41
    assert result.debug_info["depth_age_frames"] == 1
    assert result.debug_info["depth_reused_cursor_only"] == 1


def test_native_coreml_capture_is_enabled_for_macos_network_stream(monkeypatch):
    monkeypatch.setattr("stereo_runtime.pipeline.platform.system", lambda: "Darwin")
    monkeypatch.setenv("D2S_MAC_STREAM_NATIVE_IO", "1")

    assert _native_coreml_capture_enabled(
        SimpleNamespace(run_mode="RTMP Streamer", application_runtime_target="network_stream")
    )
    assert not _native_coreml_capture_enabled(
        SimpleNamespace(run_mode="RTMP Streamer", application_runtime_target="local_viewer")
    )
    assert _native_coreml_capture_enabled(
        SimpleNamespace(run_mode="Local Viewer", application_runtime_target="local_viewer")
    )


@pytest.mark.parametrize(
    ("source_size", "scale", "expected"),
    [
        ((1920, 1200), "4K / 100%", (1920, 1200)),
        ((3840, 2160), "4K / 100%", (3840, 2160)),
        ((3840, 2160), "1K / 50%", (1920, 1080)),
        ((3840, 2400), "1K / 50%", (1920, 1200)),
    ],
)
def test_scaled_render_size_preserves_source_aspect_ratio(source_size, scale, expected):
    assert _resolve_pipeline_render_size(
        source_size,
        RenderSizeConfig(scale_factor=scale),
    ) == expected


def test_pipeline_caps_render_size_to_target_display_without_distorting_aspect_ratio():
    assert _resolve_pipeline_render_size(
        (3840, 1920),
        RenderSizeConfig(),
        (1920, 1080),
    ) == (1920, 960)


@pytest.mark.parametrize(
    ("display_mode", "expected_limit"),
    [
        ("Half-SBS", (1920, 1080)),
        ("Full-SBS", (960, 1080)),
        ("Full Side by Side", (960, 1080)),
        ("Half-TAB", (1920, 1080)),
        ("Full-TAB", (1920, 540)),
    ],
)
def test_display_size_limit_accounts_for_stereo_packing_direction(display_mode, expected_limit):
    assert processing_size_limit_for_display((1920, 1080), display_mode) == expected_limit


def test_save_preprocess_image_diagnostic_exports_exact_pre_inference_rgb(tmp_path):
    import cv2
    import numpy as np

    frame = np.zeros((2, 3, 3), dtype=np.float32)
    frame[..., 0] = 1.0
    frame[..., 1] = 0.5

    image_path, manifest_path = _save_preprocess_image_diagnostic(
        frame,
        capture_size=(3840, 2160),
        render_size=(3, 2),
        output_dir=tmp_path,
    )

    saved_rgb = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
    assert saved_rgb.shape == (2, 3, 3)
    assert tuple(saved_rgb[0, 0]) == (255, 128, 0)
    manifest = manifest_path.read_text(encoding="utf-8")
    assert '"stage": "after_capture_preprocess_before_inference"' in manifest
    assert '"capture_size": [' in manifest
    assert '"render_size": [' in manifest


def test_save_downsample_filter_comparison_exports_same_frame_candidates(tmp_path):
    import cv2
    import numpy as np

    frame_bgra = np.zeros((4, 6, 4), dtype=np.uint8)
    frame_bgra[..., 0] = np.arange(6, dtype=np.uint8) * 30
    frame_bgra[..., 1] = 80
    frame_bgra[..., 2] = 160
    frame_bgra[..., 3] = 255

    comparison_dir = _save_downsample_filter_comparison(
        frame_bgra,
        capture_size=(6, 4),
        render_size=(3, 2),
        output_dir=tmp_path,
    )

    assert comparison_dir is not None
    assert cv2.imread(str(comparison_dir / "00_source_rgb.png")).shape[:2] == (4, 6)
    for name in (
        "01_area.png",
        "02_lanczos4.png",
        "03_bicubic.png",
        "04_area_rcas_035.png",
    ):
        assert cv2.imread(str(comparison_dir / name)).shape[:2] == (2, 3)
    assert (comparison_dir / "manifest.json").is_file()


def test_parallel_depth_scheduler_enforces_effective_submission_limit():
    scheduler = object.__new__(_ParallelDepthScheduler)
    scheduler.worker_count = 3
    scheduler.effective_limit = 3
    scheduler.pending = [object(), object()]
    scheduler.trim = lambda _limit: None

    assert scheduler.can_submit() is True
    assert scheduler.set_effective_limit(2) is True
    assert scheduler.can_submit() is False
    assert scheduler.set_effective_limit(1) is True
    assert scheduler.effective_limit == 1


def test_parallel_depth_scheduler_passes_native_capture_to_coreml_worker():
    class Runtime:
        def predict_openxr_depth(
            self, frame, *, native_capture=None, capture_frame_id=None
        ):
            return frame, native_capture, capture_frame_id

    scheduler = _ParallelDepthScheduler(Runtime(), max_workers=1)
    native_capture = object()
    try:
        job = scheduler.submit(
            "meta-frame",
            native_capture=native_capture,
            capture_frame_id=42,
            frame_rgb=None,
            frame_raw=None,
            size=(1920, 1080),
            capture_start_time=1.0,
            captured_frame=None,
            render_size=(1920, 1080),
            process_latency=0.0,
        )
        assert job.future.result(timeout=1.0) == (
            "meta-frame",
            native_capture,
            42,
        )
    finally:
        scheduler.close()


def test_parallel_scheduler_backoff_and_recovery_supports_three_workers(monkeypatch):
    monkeypatch.setenv("D2S_RUNTIME_PARALLEL_ADAPTIVE_BACKOFF", "1")
    class Scheduler:
        worker_count = 3
        effective_limit = 3

        def set_effective_limit(self, limit):
            self.effective_limit = max(1, min(self.worker_count, limit))
            return True

    events = []
    loop = object.__new__(RuntimePipelineLoop)
    loop.context = SimpleNamespace(
        source_stat_inc=lambda name, **kwargs: events.append((name, kwargs)),
        breakdown_inc=lambda *args, **kwargs: None,
    )
    loop._parallel_depth_scheduler = Scheduler()
    loop._parallel_backoff_until = 0.0
    loop._parallel_recovery_after = 0.0
    monkeypatch.setattr("stereo_runtime.pipeline.time.perf_counter", lambda: 10.0)
    monkeypatch.setenv("D2S_RUNTIME_PARALLEL_BACKOFF_S", "1.5")

    loop._parallel_reduce_for_pressure("test")
    assert loop._parallel_depth_scheduler.effective_limit == 2
    loop._parallel_reduce_for_pressure("test")
    assert loop._parallel_depth_scheduler.effective_limit == 1

    monkeypatch.setattr("stereo_runtime.pipeline.time.perf_counter", lambda: 11.6)
    loop._parallel_recover_if_ready()
    assert loop._parallel_depth_scheduler.effective_limit == 2
    monkeypatch.setattr("stereo_runtime.pipeline.time.perf_counter", lambda: 13.2)
    loop._parallel_recover_if_ready()
    assert loop._parallel_depth_scheduler.effective_limit == 3
    assert [name for name, _kwargs in events] == [
        "runtime_parallel_backoff",
        "runtime_parallel_backoff",
        "runtime_parallel_recovery",
        "runtime_parallel_recovery",
    ]


def test_parallel_adaptive_backoff_can_be_disabled(monkeypatch):
    monkeypatch.setenv("D2S_RUNTIME_PARALLEL_ADAPTIVE_BACKOFF", "0")
    assert _runtime_parallel_adaptive_backoff_enabled() is False

    class Scheduler:
        worker_count = 2
        effective_limit = 2

    events = []
    loop = object.__new__(RuntimePipelineLoop)
    loop.context = SimpleNamespace(
        source_stat_inc=lambda name, **kwargs: events.append(name),
        breakdown_inc=lambda *args, **kwargs: None,
    )
    loop._parallel_depth_scheduler = Scheduler()
    loop._parallel_reduce_for_pressure("test")

    assert loop._parallel_depth_scheduler.effective_limit == 2
    assert events == []


@pytest.mark.parametrize("run_mode", ["Viewer", "Local Viewer"])
def test_coreml_viewer_parallel_pending_defaults_to_two_on_macos(monkeypatch, run_mode):
    monkeypatch.setattr(sys_module, "platform", "darwin")
    monkeypatch.setattr(pipeline_module.platform, "system", lambda: "Darwin")
    monkeypatch.delenv("D2S_RUNTIME_PENDING_CUDA_DEPTH", raising=False)
    monkeypatch.delenv("D2S_RUNTIME_PARALLEL_MPS", raising=False)
    runtime = SimpleNamespace(
        depth_provider=SimpleNamespace(pipeline_slot_count=2),
        config=SimpleNamespace(profile_sync=False),
        _resolved_stereo_compute_backend="",
    )
    context = SimpleNamespace(
        run_mode=run_mode,
        runtime_config=SimpleNamespace(
            parallel_inference=True,
            parallel_inference_workers=2,
            use_coreml=True,
        ),
        stereo_runtime=runtime,
    )

    assert _runtime_pending_depth_limit(context) == 2


def test_local_viewer_parallel_requires_native_coreml_on_macos(monkeypatch):
    monkeypatch.setattr(sys_module, "platform", "darwin")
    monkeypatch.setattr(pipeline_module.platform, "system", lambda: "Darwin")
    monkeypatch.delenv("D2S_RUNTIME_PENDING_CUDA_DEPTH", raising=False)
    monkeypatch.delenv("D2S_RUNTIME_PARALLEL_MPS", raising=False)
    context = SimpleNamespace(
        run_mode="Local Viewer",
        runtime_config=SimpleNamespace(
            parallel_inference=True,
            parallel_inference_workers=2,
            use_coreml=False,
        ),
        stereo_runtime=SimpleNamespace(
            depth_provider=SimpleNamespace(pipeline_slot_count=2),
            config=SimpleNamespace(profile_sync=False),
            _resolved_stereo_compute_backend="",
        ),
    )

    assert _runtime_pending_depth_limit(context) == 1


def test_coreml_viewer_parallel_pending_respects_explicit_mps_disable(monkeypatch):
    monkeypatch.setattr(sys_module, "platform", "darwin")
    monkeypatch.setattr(pipeline_module.platform, "system", lambda: "Darwin")
    monkeypatch.delenv("D2S_RUNTIME_PENDING_CUDA_DEPTH", raising=False)
    monkeypatch.setenv("D2S_RUNTIME_PARALLEL_MPS", "0")
    runtime = SimpleNamespace(
        depth_provider=SimpleNamespace(pipeline_slot_count=2),
        config=SimpleNamespace(profile_sync=False),
        _resolved_stereo_compute_backend="",
    )
    context = SimpleNamespace(
        run_mode="Viewer",
        runtime_config=SimpleNamespace(
            parallel_inference=True,
            parallel_inference_workers=2,
            use_coreml=True,
        ),
        stereo_runtime=runtime,
    )

    assert _runtime_pending_depth_limit(context) == 1


def test_coreml_viewer_parallel_enables_adaptive_backoff_by_default(monkeypatch):
    monkeypatch.delenv("D2S_RUNTIME_PARALLEL_ADAPTIVE_BACKOFF", raising=False)
    context = SimpleNamespace(
        run_mode="Viewer",
        runtime_config=SimpleNamespace(
            parallel_inference=True,
            parallel_inference_workers=2,
            use_coreml=True,
        ),
        stereo_runtime=SimpleNamespace(
            depth_provider=SimpleNamespace(pipeline_slot_count=2)
        ),
    )

    assert _runtime_parallel_adaptive_backoff_enabled(context) is True


def test_local_media_depth_prefetch_enables_adaptive_backoff_by_default(monkeypatch):
    monkeypatch.delenv("D2S_RUNTIME_PARALLEL_ADAPTIVE_BACKOFF", raising=False)
    context = SimpleNamespace(
        run_mode="Local Viewer",
        capture_mode="File",
        runtime_config=SimpleNamespace(
            parallel_inference=True,
            parallel_inference_workers=2,
            use_coreml=False,
        ),
        stereo_runtime=SimpleNamespace(
            depth_provider=SimpleNamespace(pipeline_slot_count=2)
        ),
    )

    assert _runtime_parallel_adaptive_backoff_enabled(context) is True


def test_openxr_media_depth_prefetch_is_disabled_by_default(monkeypatch):
    monkeypatch.delenv("D2S_MEDIA_DEPTH_PREFETCH", raising=False)
    monkeypatch.delenv("D2S_RUNTIME_PARALLEL_ADAPTIVE_BACKOFF", raising=False)
    context = SimpleNamespace(
        run_mode="OpenXR",
        capture_mode="File",
        runtime_config=SimpleNamespace(
            parallel_inference=True,
            parallel_inference_workers=2,
            use_coreml=False,
        ),
        stereo_runtime=SimpleNamespace(
            depth_provider=SimpleNamespace(pipeline_slot_count=2)
        ),
    )

    assert _runtime_media_depth_prefetch_enabled(context) is False
    assert _runtime_parallel_adaptive_backoff_enabled(context) is False


def test_streaming_media_depth_prefetch_is_disabled_by_default(monkeypatch):
    monkeypatch.delenv("D2S_MEDIA_DEPTH_PREFETCH", raising=False)
    context = SimpleNamespace(
        run_mode="Viewer",
        output_transport="encoded_stream",
        capture_mode="File",
        runtime_config=SimpleNamespace(
            parallel_inference=False,
            parallel_inference_workers=1,
            use_coreml=False,
        ),
        stereo_runtime=SimpleNamespace(
            depth_provider=SimpleNamespace(pipeline_slot_count=2)
        ),
    )

    assert _runtime_media_depth_prefetch_enabled(context) is False
    context.output_transport = "local_fullscreen"
    assert _runtime_media_depth_prefetch_enabled(context) is True



def test_coreml_viewer_parallel_adaptive_backoff_can_be_disabled(monkeypatch):
    monkeypatch.setenv("D2S_RUNTIME_PARALLEL_ADAPTIVE_BACKOFF", "0")
    context = SimpleNamespace(
        run_mode="Viewer",
        runtime_config=SimpleNamespace(
            parallel_inference=True,
            parallel_inference_workers=2,
            use_coreml=True,
        ),
        stereo_runtime=SimpleNamespace(
            depth_provider=SimpleNamespace(pipeline_slot_count=2)
        ),
    )

    assert _runtime_parallel_adaptive_backoff_enabled(context) is False


def test_presenter_pressure_temporarily_limits_parallel_depth_and_recovers(monkeypatch):
    monkeypatch.setenv("D2S_RUNTIME_PRESENTER_BACKPRESSURE", "1")
    pressure = {"active": True}
    loop = object.__new__(RuntimePipelineLoop)
    loop.context = _dual_pending_context()
    loop.context.openxr_presenter_pressure = lambda: pressure["active"]
    loop._parallel_depth_scheduler = SimpleNamespace(effective_limit=2)
    loop._dual_pending_cooldown_until = 0.0
    loop._presenter_backpressure_active = False

    assert loop._pending_depth_limit() == 1
    assert loop._presenter_backpressure_active is True

    pressure["active"] = False
    assert loop._pending_depth_limit() == 2
    assert loop._presenter_backpressure_active is False


def test_openxr_media_disables_presenter_backpressure_by_default(monkeypatch):
    monkeypatch.delenv("D2S_RUNTIME_PRESENTER_BACKPRESSURE", raising=False)
    context = SimpleNamespace(
        run_mode="OpenXR",
        capture_mode="File",
        openxr_presenter_pressure=lambda: True,
    )

    assert _runtime_presenter_backpressure_enabled(context) is False


def test_openxr_live_input_keeps_presenter_backpressure_default(monkeypatch):
    monkeypatch.delenv("D2S_RUNTIME_PRESENTER_BACKPRESSURE", raising=False)
    context = SimpleNamespace(
        run_mode="OpenXR",
        capture_mode="Monitor",
        openxr_presenter_pressure=lambda: True,
    )

    assert _runtime_presenter_backpressure_enabled(context) is True


def test_output_queue_cooldown_applies_with_parallel_scheduler(monkeypatch):
    loop = object.__new__(RuntimePipelineLoop)
    loop.context = _dual_pending_context()
    loop.context.openxr_presenter_pressure = lambda: False
    loop._parallel_depth_scheduler = SimpleNamespace(effective_limit=2)
    loop._dual_pending_cooldown_until = 11.0
    loop._presenter_backpressure_active = False
    monkeypatch.setattr("stereo_runtime.pipeline.time.perf_counter", lambda: 10.0)

    assert loop._pending_depth_limit() == 1


def test_openxr_motion_gate_matches_legacy_default(monkeypatch):
    monkeypatch.delenv("D2S_RUNTIME_MOTION_GATE", raising=False)

    assert _runtime_motion_gate_enabled(SimpleNamespace(run_mode="OpenXR")) is False


def test_motion_gate_can_be_enabled_explicitly(monkeypatch):
    monkeypatch.setenv("D2S_RUNTIME_MOTION_GATE", "1")

    assert _runtime_motion_gate_enabled(SimpleNamespace(run_mode="OpenXR")) is True


def test_motion_gate_can_be_disabled_explicitly(monkeypatch):
    monkeypatch.setenv("D2S_RUNTIME_MOTION_GATE", "0")

    assert _runtime_motion_gate_enabled(SimpleNamespace(run_mode="OpenXR")) is False


def test_motion_sample_is_snapshot_when_input_storage_is_reused():
    import torch

    frame = torch.zeros((1, 3, 36, 64), dtype=torch.float32)
    previous = _motion_sample(frame)
    frame.fill_(1.0)
    current = _motion_sample(frame)

    assert _motion_score(previous, current) == 1.0


def test_cursor_only_rgb_change_ignores_pointer_region_but_not_scene_motion():
    import torch

    previous = torch.zeros((3, 54, 96), dtype=torch.float16)
    pointer_update = previous.clone()
    pointer_update[:, 24:29, 46:51] = 1.0
    assert _cursor_only_rgb_change(
        previous,
        pointer_update,
        (0.5, 0.5),
        (0.5, 0.5),
        (3840, 2160),
    )

    scene_update = pointer_update.clone()
    scene_update[:, 8:12, 8:12] = 1.0
    assert not _cursor_only_rgb_change(
        previous,
        scene_update,
        (0.5, 0.5),
        (0.5, 0.5),
        (3840, 2160),
    )


def test_cursor_depth_reuse_covers_openxr_and_local_fullscreen_only():
    from stereo_runtime.pipeline import _supports_cursor_depth_reuse

    assert _supports_cursor_depth_reuse(
        SimpleNamespace(run_mode="OpenXR", output_transport="openxr_swapchain")
    )
    assert _supports_cursor_depth_reuse(
        SimpleNamespace(run_mode="Viewer", output_transport="local_fullscreen")
    )
    assert not _supports_cursor_depth_reuse(
        SimpleNamespace(run_mode="Viewer", output_transport="local_window")
    )
    assert not _supports_cursor_depth_reuse(
        SimpleNamespace(run_mode="Viewer", output_transport="encoded_stream")
    )


def test_openxr_pipeline_keeps_deferred_vulkan_request_path():
    source = (APP_ROOT / "stereo_runtime/pipeline.py").read_text(
        encoding="utf-8"
    )

    assert "ctx.stereo_runtime.process_openxr_frame(" in source
    assert "openxr_result_from_stereo_result" not in source
    assert 'output_mode="full_synthesis_eyes"' in source


def test_publish_runtime_item_marks_inference_pipeline_ready():
    ready = threading.Event()
    runtime_q = queue.Queue(maxsize=1)
    loop = object.__new__(RuntimePipelineLoop)
    loop.context = SimpleNamespace(
        runtime_q=runtime_q,
        runtime_ready_event=ready,
        queue_put_latest=lambda q, item: q.put_nowait(item),
        breakdown_inc=lambda *args, **kwargs: None,
        breakdown_add_time=lambda *args, **kwargs: None,
        source_stat_inc=lambda *args, **kwargs: None,
    )
    loop._pending_cuda_poll_interval_s = 0.002

    loop._publish_runtime_item((object(), 1.0, 0.01, 0.02, None))

    assert ready.is_set()
    assert runtime_q.qsize() == 1
    assert loop._pending_cuda_poll_interval_s == 0.001


@pytest.mark.parametrize("run_mode", ["Viewer", "Local Viewer", "OpenXR"])
@pytest.mark.parametrize("pending_since", [None, 1.03])
def test_publication_reports_gpu_completion_time_in_every_run_mode(monkeypatch, run_mode, pending_since):
    monkeypatch.setattr(pipeline_module.time, "perf_counter", lambda: 1.08)
    runtime_q = queue.Queue(maxsize=1)
    loop = object.__new__(RuntimePipelineLoop)
    loop.context = SimpleNamespace(
        run_mode=run_mode,
        runtime_q=runtime_q,
        queue_put_latest=lambda q, item: q.put_nowait(item),
        breakdown_inc=lambda *args, **kwargs: None,
        breakdown_add_time=lambda *args, **kwargs: None,
        source_stat_inc=lambda *args, **kwargs: None,
    )
    result = SimpleNamespace(debug_info={
        "runtime_ready_at": 1.03,
        "capture_to_runtime_ready_ms": 30.0,
        "runtime_execution_ms": 20.0,
    })

    loop._publish_runtime_item((result, 1.0, 0.01, 0.02, pending_since))

    assert runtime_q.get_nowait()[0] is result
    assert result.debug_info["viewer_ready_at"] == 1.08
    assert result.debug_info["runtime_execution_ms"] == 20.0
    wait_ms = 0.0 if pending_since is None else 50.0
    assert result.debug_info["runtime_ready_at"] == 1.08
    assert result.debug_info["capture_to_runtime_ready_ms"] == pytest.approx(80.0)
    assert result.debug_info["runtime_gpu_wait_ms"] == pytest.approx(wait_ms)
    assert result.debug_info["runtime_completion_ms"] == pytest.approx(20.0 + wait_ms)


def test_cuda_timing_events_are_recorded_after_gpu_completion():
    class FakeCudaEvent:
        def __init__(self, ready, elapsed_ms=0.0):
            self.ready = ready
            self.elapsed_ms = elapsed_ms

        def query(self):
            return self.ready

        def elapsed_time(self, end):
            return end.elapsed_ms

    ready_event = FakeCudaEvent(False)
    start_event = FakeCudaEvent(False)
    end_event = FakeCudaEvent(False, elapsed_ms=2.5)
    recorded = []
    runtime_q = queue.Queue(maxsize=1)
    loop = object.__new__(RuntimePipelineLoop)
    loop.context = SimpleNamespace(
        runtime_q=runtime_q,
        runtime_ready_event=threading.Event(),
        queue_put_latest=lambda q, item: q.put_nowait(item),
        breakdown_inc=lambda *args, **kwargs: None,
        breakdown_add_time=lambda name, value: (
            recorded.append((name, value)) if name.startswith("rt_gpu_") else None
        ),
        source_stat_inc=lambda *args, **kwargs: None,
    )
    loop._pending_cuda_timing_results = []
    loop._pending_cuda_poll_interval_s = 0.002
    result = SimpleNamespace(
        debug_info={},
        cuda_ready_event=ready_event,
        cuda_timing_events={"start": start_event, "depth": end_event},
    )

    loop._publish_runtime_item((result, 1.0, 0.01, 0.02, None))

    assert recorded == []
    assert loop._pending_cuda_timing_results == [result]
    ready_event.ready = True
    start_event.ready = True
    end_event.ready = True
    loop._publish_ready_cuda_timing_results()
    assert recorded == [("rt_gpu_depth", 0.0025)]
    assert loop._pending_cuda_timing_results == []


def test_pending_cuda_retains_latest_raw_frame():
    raw_q = queue.Queue(maxsize=1)
    raw_q.put_nowait("latest-frame")
    stats = []
    breakdown = []
    waits = []
    shutdown = threading.Event()
    loop = object.__new__(RuntimePipelineLoop)
    loop.context = SimpleNamespace(
        raw_q=raw_q,
        time_sleep=1.0 / 60.0,
        shutdown_event=SimpleNamespace(
            is_set=shutdown.is_set,
            wait=lambda seconds: waits.append(seconds),
        ),
        source_stat_inc=lambda name, *args, **kwargs: stats.append(name),
        breakdown_inc=lambda name, *args, **kwargs: breakdown.append(name),
    )
    loop._pending_cuda_poll_interval_s = 0.001

    loop._retain_latest_raw_while_cuda_pending()
    loop._retain_latest_raw_while_cuda_pending()

    assert raw_q.get_nowait() == "latest-frame"
    assert stats == ["runtime_pending_cuda_inflight", "runtime_pending_cuda_inflight"]
    assert breakdown == ["runtime_pending_cuda_inflight", "runtime_pending_cuda_inflight"]
    assert waits == [0.001, 0.002]
    assert loop._pending_cuda_poll_interval_s == 0.002


def test_cuda_ready_event_uses_gpu_waitable_event(monkeypatch):
    import torch

    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    event = SimpleNamespace(wait=lambda: None, query=lambda: False)

    assert _cuda_event_ready(event) is True


@pytest.mark.parametrize("run_mode", ["Viewer", "Local Viewer"])
@pytest.mark.parametrize("complete", [False, True])
def test_local_viewer_waits_for_cuda_completion(monkeypatch, run_mode, complete):
    import torch

    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    event = SimpleNamespace(wait=lambda: None, query=lambda: complete)
    ctx = SimpleNamespace(run_mode=run_mode)

    assert _cuda_event_ready(event, ctx=ctx) is complete
    assert _cuda_event_ready(None, ctx=ctx) is True


def test_openxr_retains_cuda_event_gpu_wait_handoff(monkeypatch):
    import torch

    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    event = SimpleNamespace(wait=lambda: None, query=lambda: False)

    assert _cuda_event_ready(event, ctx=SimpleNamespace(run_mode="OpenXR")) is True


@pytest.mark.parametrize("older_complete", [False, True])
def test_local_viewer_pending_queue_publishes_completed_frames_only(monkeypatch, older_complete):
    import torch

    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    newest_complete = False
    older = SimpleNamespace(
        cuda_ready_event=SimpleNamespace(wait=lambda: None, query=lambda: older_complete)
    )
    newest = SimpleNamespace(
        cuda_ready_event=SimpleNamespace(wait=lambda: None, query=lambda: newest_complete)
    )
    loop = RuntimePipelineLoop.__new__(RuntimePipelineLoop)
    loop.context = SimpleNamespace(run_mode="Viewer")
    loop._pending_runtime_items = [(older,), (newest,)]
    loop._pending_depth_limit = lambda: 2
    published = []
    loop._publish_runtime_item = published.append

    assert loop._publish_ready_pending_items() == int(older_complete)
    assert published == ([(older,)] if older_complete else [])
    assert loop._pending_runtime_items[-1] == (newest,)

    newest_complete = True
    assert loop._publish_ready_pending_items() == 1
    assert published[-1] == (newest,)
    assert loop._pending_runtime_items == []


def test_rocm_ready_event_keeps_query_pending_path(monkeypatch):
    import torch

    monkeypatch.setattr(torch.version, "hip", "7.0", raising=False)
    event = SimpleNamespace(wait=lambda: None, query=lambda: False)

    assert _cuda_event_ready(event) is False


def test_rocm_query_failure_stops_pipeline_without_publishing_or_rebuilding():
    from viewer.rocm_vulkan_interop import RocmCompletionEventError

    failures = []
    shutdown = threading.Event()
    runtime_q = queue.Queue()

    def query():
        raise RocmCompletionEventError("hipEventQuery", 719)

    def handle_error(exc):
        failures.append(exc)
        return True

    loop = RuntimePipelineLoop(SimpleNamespace(
        run_mode="OpenXR",
        shutdown_event=shutdown,
        runtime_q=runtime_q,
        is_hard_idle=lambda: False,
        is_source_paused=lambda: False,
        log_source_health=lambda: None,
        source_stat_inc=lambda *_args, **_kwargs: None,
        on_rocm_device_error=handle_error,
    ))
    loop._pending_runtime_items = [(SimpleNamespace(cuda_ready_event=SimpleNamespace(query=query)),)]
    loop._rebuild_after_consecutive_failures = lambda: pytest.fail("rebuild on a failed HIP device")

    loop.run()

    assert shutdown.is_set()
    assert runtime_q.empty()
    assert len(failures) == 1
    assert failures[0].code == 719


@pytest.mark.parametrize("restart", [False, True])
def test_unsupported_settings_stop_worker_cleanly_without_acknowledging(restart, capsys):
    from stereo_runtime.settings_snapshot import (
        RuntimeSettingsPipelineRebuildRequired,
        RuntimeSettingsRestartRequired,
        RuntimeSettingsSnapshot,
    )

    acknowledged = []
    snapshot = RuntimeSettingsSnapshot(
        version=17, timestamp=1.0, on_applied=lambda: acknowledged.append(True),
        **({"device": "cuda:1"} if restart else {"render_size_policy": "scaled"}),
    )
    error = RuntimeSettingsRestartRequired(snapshot) if restart else RuntimeSettingsPipelineRebuildRequired(
        snapshot, ("render_size_policy",),
    )

    def apply(*_args, **_kwargs):
        raise error

    updates = queue.Queue()
    updates.put(snapshot)
    shutdown = threading.Event()
    events = []
    ctx = SimpleNamespace(
        run_mode="Viewer", shutdown_event=shutdown,
        is_hard_idle=lambda: False, is_source_paused=lambda: False,
        log_source_health=lambda: None,
        source_stat_inc=lambda name, **values: events.append((name, values)),
        settings_update_q=updates, stereo_runtime=SimpleNamespace(apply_settings_snapshot=apply),
        stereo_active_preset="cinema",
    )
    loop = RuntimePipelineLoop(ctx)
    loop._rebuild_after_consecutive_failures = lambda: pytest.fail("unsupported settings are not inference failures")
    loop.run()
    assert shutdown.is_set()
    assert acknowledged == []
    assert events == [("settings_restart_required", {"last_settings_version": 17, "last_error": str(error)})]
    assert "controlled restart" in capsys.readouterr().out
    assert updates.empty()


def _dual_pending_context(
    *, backend="cuda_triton", slots=2, temporal=False, workers=2, run_mode="OpenXR"
):
    runtime = SimpleNamespace(
        depth_provider=SimpleNamespace(pipeline_slot_count=slots),
        config=SimpleNamespace(profile_sync=False),
        stereo_config=SimpleNamespace(temporal=temporal, convergence=0.0),
        _resolved_stereo_compute_backend=backend,
    )
    return SimpleNamespace(
        run_mode=run_mode,
        openxr_runtime_direct=False,
        stereo_active_preset="cinema",
        stereo_runtime=runtime,
        runtime_config=SimpleNamespace(parallel_inference=True, parallel_inference_workers=workers),
    )


def test_openxr_safe_dual_slot_defaults_to_two_pending(monkeypatch):
    monkeypatch.delenv("D2S_RUNTIME_PENDING_CUDA_DEPTH", raising=False)

    assert _runtime_pending_depth_limit(_dual_pending_context()) == 2


def test_media_playback_auto_enables_exact_depth_prefetch_with_safe_slots(monkeypatch):
    monkeypatch.setenv("D2S_MEDIA_DEPTH_PREFETCH", "1")
    events = []
    context = _dual_pending_context()
    context.capture_mode = "File"
    context.runtime_config = SimpleNamespace(
        parallel_inference=False,
        parallel_inference_workers=1,
    )
    context.source_stat_inc = lambda name, **values: events.append((name, values))
    loop = RuntimePipelineLoop(context)

    loop._ensure_parallel_depth_scheduler()

    assert loop._parallel_depth_scheduler is not None
    assert loop._parallel_depth_scheduler.worker_count == 2
    assert events == [("runtime_parallel_workers", {"active_workers": 2})]
    loop._parallel_depth_scheduler.close()


@pytest.mark.parametrize(
    ("run_mode", "platform", "use_coreml", "expected_workers"),
    [("Viewer", "linux", False, 2), ("Local Viewer", "darwin", True, 1)],
)
def test_viewer_depth_scheduler_uses_measured_worker_policy(
    monkeypatch, run_mode, platform, use_coreml, expected_workers
) -> None:
    monkeypatch.setattr(sys_module, "platform", platform)
    monkeypatch.setattr(
        pipeline_module.platform,
        "system",
        lambda: "Darwin" if platform == "darwin" else "Linux",
    )
    monkeypatch.delenv("D2S_RUNTIME_PARALLEL_MPS", raising=False)
    events = []
    runtime = SimpleNamespace(
        depth_provider=SimpleNamespace(pipeline_slot_count=2),
        config=SimpleNamespace(profile_sync=False),
        predict_openxr_depth=lambda _frame: None,
    )
    loop = RuntimePipelineLoop(
        SimpleNamespace(
            run_mode=run_mode,
            runtime_config=SimpleNamespace(
                parallel_inference=True,
                parallel_inference_workers=2,
                use_coreml=use_coreml,
            ),
            stereo_runtime=runtime,
            source_stat_inc=lambda name, **values: events.append((name, values)),
        )
    )

    loop._ensure_parallel_depth_scheduler()

    if expected_workers == 1:
        assert loop._parallel_depth_scheduler is None
        assert events == []
        assert loop._parallel_mps_serial_notice_emitted is True
    else:
        assert loop._parallel_depth_scheduler is not None
        assert loop._parallel_depth_scheduler.worker_count == expected_workers
        assert events == [
            ("runtime_parallel_workers", {"active_workers": expected_workers})
        ]
        loop._parallel_depth_scheduler.close()


def test_local_viewer_coreml_parallel_can_be_explicitly_enabled(monkeypatch) -> None:
    monkeypatch.setattr(sys_module, "platform", "darwin")
    monkeypatch.setattr(pipeline_module.platform, "system", lambda: "Darwin")
    monkeypatch.setenv("D2S_RUNTIME_PARALLEL_MPS", "1")
    events = []
    runtime = SimpleNamespace(
        depth_provider=SimpleNamespace(pipeline_slot_count=2),
        config=SimpleNamespace(profile_sync=False),
        predict_openxr_depth=lambda _frame: None,
    )
    loop = RuntimePipelineLoop(
        SimpleNamespace(
            run_mode="Local Viewer",
            runtime_config=SimpleNamespace(
                parallel_inference=True,
                parallel_inference_workers=2,
                use_coreml=True,
            ),
            stereo_runtime=runtime,
            source_stat_inc=lambda name, **values: events.append((name, values)),
        )
    )

    loop._ensure_parallel_depth_scheduler()

    assert loop._parallel_depth_scheduler is not None
    assert loop._parallel_depth_scheduler.worker_count == 2
    assert events == [("runtime_parallel_workers", {"active_workers": 2})]
    loop._parallel_depth_scheduler.close()


def test_viewer_dual_pending_supports_ordered_temporal_synthesis(monkeypatch):
    monkeypatch.delenv("D2S_RUNTIME_PENDING_CUDA_DEPTH", raising=False)

    assert _runtime_pending_depth_limit(
        _dual_pending_context(run_mode="Viewer", temporal=True)
    ) == 2


def test_openxr_temporal_pipeline_keeps_existing_single_pending_limit(monkeypatch):
    monkeypatch.delenv("D2S_RUNTIME_PENDING_CUDA_DEPTH", raising=False)

    assert _runtime_pending_depth_limit(_dual_pending_context(temporal=True)) == 1


def test_openxr_three_slot_defaults_to_three_pending(monkeypatch):
    monkeypatch.delenv("D2S_RUNTIME_PENDING_CUDA_DEPTH", raising=False)

    assert _runtime_pending_depth_limit(_dual_pending_context(slots=3, workers=3)) == 3


def test_openxr_dual_pending_can_be_forced_back_to_one(monkeypatch):
    monkeypatch.setenv("D2S_RUNTIME_PENDING_CUDA_DEPTH", "1")

    assert _runtime_pending_depth_limit(_dual_pending_context()) == 1


def test_openxr_dual_pending_requires_explicit_experimental_override(monkeypatch):
    monkeypatch.setenv("D2S_RUNTIME_PENDING_CUDA_DEPTH", "2")

    assert _runtime_pending_depth_limit(_dual_pending_context()) == 2


def test_vulkan_deferred_pipeline_remains_single_pending(monkeypatch):
    monkeypatch.delenv("D2S_RUNTIME_PENDING_CUDA_DEPTH", raising=False)

    assert _runtime_pending_depth_limit(_dual_pending_context(backend="vulkan")) == 1


def test_unisolated_depth_provider_remains_single_pending(monkeypatch):
    monkeypatch.delenv("D2S_RUNTIME_PENDING_CUDA_DEPTH", raising=False)

    assert _runtime_pending_depth_limit(_dual_pending_context(slots=1)) == 1


def test_dual_pending_backs_off_when_presenter_has_not_consumed_output():
    runtime_q = queue.Queue(maxsize=1)
    runtime_q.put_nowait("previous")
    loop = object.__new__(RuntimePipelineLoop)
    loop.context = _dual_pending_context()
    loop.context.runtime_q = runtime_q
    loop.context.runtime_ready_event = None
    loop.context.queue_put_latest = lambda q, item: (q.get_nowait(), q.put_nowait(item))
    loop.context.breakdown_inc = lambda *args, **kwargs: None
    loop.context.breakdown_add_time = lambda *args, **kwargs: None
    loop.context.source_stat_inc = lambda *args, **kwargs: None
    loop._dual_pending_cooldown_until = 0.0
    loop._last_algorithm_output_time = 0.0

    loop._publish_runtime_item((object(), 1.0, 0.01, 0.02, None))

    assert loop._pending_depth_limit() == 1


def test_pipeline_rebuilds_provider_after_consecutive_failures(monkeypatch):
    calls = []

    class Runtime:
        def _rebuild_depth_provider(self):
            calls.append("rebuild")

        def reset_temporal(self):
            calls.append("reset")

    stats = []
    loop = object.__new__(RuntimePipelineLoop)
    loop.context = SimpleNamespace(
        stereo_runtime=Runtime(),
        source_stat_inc=lambda name, *args, **kwargs: stats.append(name),
    )
    loop._consecutive_runtime_errors = 3
    monkeypatch.setenv("D2S_RUNTIME_REBUILD_AFTER_ERRORS", "3")

    loop._rebuild_after_consecutive_failures()

    assert calls == ["rebuild", "reset"]
    assert "runtime_adapter_rebuilds" in stats
    assert loop._consecutive_runtime_errors == 0


def test_pipeline_does_not_rebuild_before_threshold(monkeypatch):
    calls = []

    class Runtime:
        def _rebuild_depth_provider(self):
            calls.append("rebuild")

    loop = object.__new__(RuntimePipelineLoop)
    loop.context = SimpleNamespace(
        stereo_runtime=Runtime(),
        source_stat_inc=lambda *args, **kwargs: None,
    )
    loop._consecutive_runtime_errors = 2
    monkeypatch.setenv("D2S_RUNTIME_REBUILD_AFTER_ERRORS", "3")

    loop._rebuild_after_consecutive_failures()

    assert calls == []
    assert loop._consecutive_runtime_errors == 2


def test_prepare_frame_input_uses_directml_native_bridge_and_records_decision(monkeypatch):
    from utils.display_info import DisplayInfo

    monkeypatch.setattr(
        "utils.display_info.enumerate_displays",
        lambda: [
            DisplayInfo(
                capture_index=1,
                display_number=1,
                left=0,
                top=0,
                width=1920,
                height=1080,
                stable_id="cg:1552:41036:4251086178",
                name="iMac",
                manufacturer="1552",
                model="iMac",
                serial="4251086178",
            ),
            DisplayInfo(
                capture_index=2,
                display_number=2,
                left=1920,
                top=0,
                width=1920,
                height=1080,
                stable_id="cg:2198:39711:3271970828",
                name="VITURE",
                manufacturer="2198",
                model="VITURE",
                serial="3271970828",
            ),
        ],
    )
    class SharedResource:
        adapter_luid = 0x10
        format = "BGRA8"
        width = 16
        height = 8
        shared_handle = 1

        def to_directml_tensor(self):
            return "dml-tensor"

    resource = SharedResource()
    captured = CapturedFrame(
        resource,
        8,
        1.0,
        native_resource=resource,
        cpu_compat_frame="cpu-frame",
    )
    runtime = SimpleNamespace(
        provider_report=lambda: {"depth_backend": "directml"},
        config=SimpleNamespace(adapter_luid=0x10),
        _vulkan_stereo_backend=None,
        _vulkan_context=None,
    )
    ctx = SimpleNamespace(stereo_runtime=runtime)

    assert _prepare_frame_input(ctx, captured, "cpu-frame") == "dml-tensor"
    assert captured.metadata["directml_resource_mode"] == "shared"
    assert captured.metadata["directml_zero_copy_ready"] is True


def test_backend_status_log_reports_explicit_resource_fallback(capsys):
    runtime = SimpleNamespace(
        provider_report=lambda: {
            "depth_backend": "cpu",
            "attempts": [{"backend": "tensorrt", "status": "failed"}],
            "fallback_reason": "TensorRT unavailable",
        },
        config=SimpleNamespace(device="cpu"),
        _resolved_stereo_compute_backend="torch",
        _stereo_compute_backend_reason="vulkan_unavailable",
    )
    loop = object.__new__(RuntimePipelineLoop)
    loop.context = SimpleNamespace(stereo_runtime=runtime)
    loop._backend_status_emitted = False

    loop._emit_backend_status_once({
        "capture_mode": "monitor",
        "capture_tool": "WindowsCapture",
        "capture_adapter_luid": 7,
        "capture_resource_kind": "d3d11_texture",
        "capture_resource_format": "BGRA8",
        "capture_gpu_to_cpu": True,
        "capture_gpu_copy_count": 1,
        "capture_zero_copy": False,
        "capture_zero_copy_ready": False,
    })

    line = capsys.readouterr().out.strip()
    assert line.startswith("[D2S_BACKEND_STATUS] ")
    payload = json.loads(line.split(" ", 1)[1])
    assert payload["depth_backend"] == "cpu"
    assert payload["gpu_to_cpu"] is True
    assert payload["gpu_copy_count"] == 1
    assert payload["zero_copy"] is False
    assert "TensorRT unavailable" in payload["fallback_reasons"]
    loop._emit_backend_status_once({})
    assert capsys.readouterr().out == ""


def test_backend_status_log_treats_direct_sbs_path_as_resolved(capsys):
    runtime = SimpleNamespace(
        provider_report=lambda: {"depth_backend": "tensorrt_native"},
        config=SimpleNamespace(device="cuda:0"),
        _resolved_stereo_compute_backend=None,
        _stereo_compute_backend_reason="not_resolved",
    )
    loop = object.__new__(RuntimePipelineLoop)
    loop.context = SimpleNamespace(stereo_runtime=runtime)
    loop._backend_status_emitted = False

    loop._emit_backend_status_once({
        "sbs_backend": "triton_half_sbs",
        "capture_zero_copy": True,
        "capture_zero_copy_ready": True,
    })

    line = capsys.readouterr().out.strip()
    payload = json.loads(line.split(" ", 1)[1])
    assert payload["fallback"] is False
    assert payload["fallback_reasons"] == []
    assert payload["stereo_backend"] == "triton_half_sbs"
    assert payload["stereo_backend_reason"] == "frame_sbs_backend_selected"
    assert payload["sbs_backend"] == "triton_half_sbs"


def test_backend_status_waits_for_capture_telemetry(capsys):
    runtime = SimpleNamespace(
        provider_report=lambda: {"depth_backend": "tensorrt_native"},
        config=SimpleNamespace(device="cuda:0"),
        _resolved_stereo_compute_backend="cuda_triton",
        _stereo_compute_backend_reason="selected_by_priority",
    )
    loop = object.__new__(RuntimePipelineLoop)
    loop.context = SimpleNamespace(stereo_runtime=runtime)
    loop._backend_status_emitted = False
    loop._backend_status_deferred_frames = 0

    loop._emit_backend_status_once({
        "capture_mode": "Monitor",
        "capture_tool": "WindowsCaptureCUDA",
    })
    assert capsys.readouterr().out == ""
    assert loop._backend_status_emitted is False

    loop._emit_backend_status_once({
        "capture_mode": "Monitor",
        "capture_zero_copy": True,
        "capture_zero_copy_ready": True,
    })
    line = capsys.readouterr().out.strip()
    assert line.startswith("[D2S_BACKEND_STATUS] ")
    payload = json.loads(line.split(" ", 1)[1])
    assert payload["zero_copy"] is True
    assert payload["fallback"] is False
    assert loop._backend_status_emitted is True


def test_backend_status_labels_rocm_vendor_and_hip_triton(capsys):
    runtime = SimpleNamespace(
        provider_report=lambda: {"depth_backend": "migraphx_rocm"},
        config=SimpleNamespace(device="cuda:0"),
        _resolved_stereo_compute_backend="cuda_triton",
        _stereo_compute_backend_reason="selected_by_priority",
    )
    loop = object.__new__(RuntimePipelineLoop)
    loop.context = SimpleNamespace(stereo_runtime=runtime)
    loop._backend_status_emitted = False

    loop._emit_backend_status_once({
        "capture_mode": "Monitor",
        "capture_resource_kind": "rocm_tensor",
        "capture_zero_copy": True,
        "capture_zero_copy_ready": True,
    })

    line = capsys.readouterr().out.strip()
    payload = json.loads(line.split(" ", 1)[1])
    assert payload["gpu_vendor"] == "amd"
    assert payload["depth_backend"] == "migraphx_rocm"
    assert payload["stereo_backend"] == "rocm_triton"
    assert payload["coreml_fallback"] is False


def test_cuda_capture_disables_previously_enabled_openxr_cuda_graph():
    snapshots = []

    class Runtime:
        config = SimpleNamespace(depth_backend="tensorrt_native", use_cuda_graph=True)

        def apply_settings_snapshot(self, snapshot, *, active_preset):
            snapshots.append(snapshot)
            self.config.use_cuda_graph = snapshot.use_cuda_graph

    stats = []
    ctx = SimpleNamespace(
        stereo_runtime=Runtime(),
        stereo_active_preset="quality_4k",
        source_stat_inc=lambda name, *args, **kwargs: stats.append(name),
    )

    _enable_openxr_depth_cuda_graph_if_needed(
        ctx,
        True,
        SimpleNamespace(capture_tool="WindowsCaptureCUDA", capture_mode="Monitor"),
    )

    assert [snapshot.use_cuda_graph for snapshot in snapshots] == [False]
    assert ctx.stereo_runtime.config.use_cuda_graph is False
    assert "openxr_depth_cuda_graph_disabled_cuda_capture" in stats


def test_cuda_capture_keeps_openxr_cuda_graph_when_prewarmed():
    snapshots = []

    class Runtime:
        config = SimpleNamespace(depth_backend="tensorrt_native", use_cuda_graph=True)
        depth_provider = SimpleNamespace(
            _provider=SimpleNamespace(_cuda_graph_prepared=True),
        )

        def apply_settings_snapshot(self, snapshot, *, active_preset):
            snapshots.append(snapshot)

    stats = []
    ctx = SimpleNamespace(
        stereo_runtime=Runtime(),
        stereo_active_preset="quality_4k",
        source_stat_inc=lambda name, *args, **kwargs: stats.append(name),
    )

    _enable_openxr_depth_cuda_graph_if_needed(
        ctx,
        True,
        SimpleNamespace(capture_tool="WindowsCaptureCUDA", capture_mode="Monitor"),
    )

    assert snapshots == []
    assert ctx.stereo_runtime.config.use_cuda_graph is True
    assert "openxr_depth_cuda_graph_preserved_cuda_capture" in stats


def test_video_media_capture_keeps_openxr_cuda_graph_enabled():
    snapshots = []

    class Runtime:
        config = SimpleNamespace(depth_backend="tensorrt_native", use_cuda_graph=True)

        def apply_settings_snapshot(self, snapshot, *, active_preset):
            snapshots.append(snapshot)
            self.config.use_cuda_graph = snapshot.use_cuda_graph

    stats = []
    ctx = SimpleNamespace(
        stereo_runtime=Runtime(),
        stereo_active_preset="quality_4k",
        source_stat_inc=lambda name, *args, **kwargs: stats.append(name),
    )

    _enable_openxr_depth_cuda_graph_if_needed(
        ctx,
        True,
        SimpleNamespace(capture_tool="WindowsCaptureCUDA", capture_mode="Video"),
    )

    assert snapshots == []
    assert ctx.stereo_runtime.config.use_cuda_graph is True
    assert stats == []


def test_gpu_runtime_warms_depth_and_stereo_before_capture(monkeypatch):
    import torch

    events = []

    class Device:
        type = "cuda"

    monkeypatch.setattr(torch, "device", lambda value: Device())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: events.append("sync"))
    monkeypatch.setattr(
        torch,
        "zeros",
        lambda shape, **kwargs: events.append(("zeros", shape)) or object(),
    )

    ctx = SimpleNamespace(
        capture_size_hint=(3840, 2160),
        device="cuda",
        stereo_runtime=SimpleNamespace(
            _predict_depth_profile=lambda rgb: events.append("depth"),
        ),
        warmup_stereo_once_for_frame=lambda rgb: events.append("stereo"),
    )

    _prewarm_gpu_runtime_before_capture(ctx, None)

    assert events == [
        ("zeros", (1, 3, 2160, 3840)),
        "depth",
        "sync",
        "stereo",
        "sync",
    ]


def test_runtime_output_device_prefers_packed_sbs_then_eyes():
    cuda = SimpleNamespace(type="cuda")
    cpu = SimpleNamespace(type="cpu")

    # Local Viewer / stream results present the packed SBS frame, so its
    # device is the one the guard must judge; host SBS stays a violation.
    sbs_result = SimpleNamespace(
        sbs=SimpleNamespace(device=cpu),
        left_eye=SimpleNamespace(device=cuda),
        right_eye=SimpleNamespace(device=cuda),
        source_rgb=None,
        depth=None,
    )
    assert _runtime_output_device(sbs_result) is cpu

    sbs_result = SimpleNamespace(
        sbs=SimpleNamespace(device=cuda),
        left_eye=None,
        right_eye=None,
        source_rgb=None,
        depth=None,
    )
    assert _runtime_output_device(sbs_result) is cuda

    # OpenXRRuntimeResult has no sbs field at all; the eyes are the output.
    openxr_result = SimpleNamespace(
        left_eye=SimpleNamespace(device=cuda),
        right_eye=SimpleNamespace(device=cuda),
        source_rgb=None,
        depth=None,
    )
    assert _runtime_output_device(openxr_result).type == "cuda"

    # A host-resident result stays reported as host so the guard can reject it.
    host_result = SimpleNamespace(
        left_eye=SimpleNamespace(device=cpu),
        right_eye=SimpleNamespace(device=cpu),
        source_rgb=None,
        depth=None,
    )
    assert _runtime_output_device(host_result).type == "cpu"

    assert _runtime_output_device(SimpleNamespace()) is None


def test_gpu_required_guard_accepts_openxr_eye_only_result():
    cuda = SimpleNamespace(type="cuda")
    runtime_result = SimpleNamespace(
        left_eye=SimpleNamespace(device=cuda),
        right_eye=SimpleNamespace(device=cuda),
        source_rgb=None,
        depth=None,
        native_stream_frame=None,
        viewer_native=None,
        native_resource_handle=None,
        native_final_sbs_surface=None,
        vulkan_compute_request=None,
        debug_info={},
    )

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

    assert output_device in {"cuda", "mps", "meta"} or native_output


def test_attach_pipeline_debug_reports_openxr_eye_device():
    cuda = SimpleNamespace(type="cuda")
    runtime_result = SimpleNamespace(
        left_eye=SimpleNamespace(device=cuda),
        right_eye=SimpleNamespace(device=cuda),
        source_rgb=None,
        depth=None,
        output_eye_size=(1920, 1080),
        debug_info={},
    )

    _attach_pipeline_debug(
        runtime_result,
        capture_size=(3840, 2160),
        render_size=(3840, 2160),
        run_mode="OpenXR",
        render_size_config=RenderSizeConfig(),
        application_runtime_target="openxr",
        gpu_required=True,
    )

    assert runtime_result.debug_info["stereo_output_device"] == str(cuda)
    assert runtime_result.debug_info["output_eye_size"] == "1920x1080"


@pytest.mark.parametrize("capture_size", [
    (1280, 720), (1920, 1080), (2560, 1440), (3840, 2160),
    (3440, 1440), (1080, 1920), (320, 200), (1366, 768),
])
@pytest.mark.parametrize("percent", ["100%", "85%", "75%", "50%"])
@pytest.mark.parametrize("align", [1, 3, 8])
def test_pipeline_quality_scale_matches_backend_even_size(capture_size, percent, align):
    import math

    config = RenderSizeConfig(scale_factor=percent, align=align)
    alignment = math.lcm(align, 2)
    factor = int(percent[:-1]) / 100.0
    expected = tuple(max(alignment, (round(side * factor) // alignment) * alignment) for side in capture_size)
    assert _resolve_pipeline_render_size(capture_size, config) == expected
    assert config.align == align


@pytest.mark.parametrize("percent", ["100%", "85%", "75%", "50%"])
def test_window_resize_uses_current_capture_size_for_rgb_and_metadata(percent):
    from capture.preprocess import capture_frame_to_rgb

    config = RenderSizeConfig(scale_factor=percent)
    for width, height in [(1366, 768), (1280, 720), (960, 540), (320, 200)]:
        raw = np.zeros((height, width, 4), dtype=np.uint8)
        captured = CapturedFrame(frame=raw, target_height=2160, timestamp=1.0, capture_size=(width, height))
        _, size, _, _ = _unpack_raw_queue_item(captured)
        processing_size = _resolve_pipeline_render_size(size, config)
        rgb = capture_frame_to_rgb(raw, processing_size, use_torch=False)
        assert (rgb.shape[1], rgb.shape[0]) == processing_size
        result = SimpleNamespace(debug_info={}, output_eye_size=processing_size)
        _attach_pipeline_debug(result, capture_size=size, render_size=processing_size,
                               run_mode="Local Viewer", render_size_config=config)
        assert result.debug_info["render_size"] == f"{rgb.shape[1]}x{rgb.shape[0]}"
        assert result.debug_info["capture_size"] == f"{width}x{height}"


def test_attach_capture_debug_keeps_frame_available_time_without_frame_id():
    captured = CapturedFrame(frame=None, target_height=720, timestamp=1.0,
                             metadata={"capture_poll_returned_at": 1.016})
    result = SimpleNamespace(debug_info={})
    _attach_capture_debug(result, captured, SimpleNamespace())
    assert result.debug_info["capture_poll_returned_at"] == 1.016


def test_gpu_prewarm_uses_final_even_processing_size(monkeypatch):
    import torch

    shapes = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_: None)
    monkeypatch.setattr(torch, "zeros", lambda shape, **_kwargs: shapes.append(shape) or SimpleNamespace(shape=shape))
    config = RenderSizeConfig(scale_factor="85%")
    context = SimpleNamespace(
        device="cuda", capture_size_hint=(1366, 768),
        stereo_runtime=SimpleNamespace(_predict_depth_profile=lambda rgb: None),
        warmup_stereo_once_for_frame=lambda rgb: None,
    )
    _prewarm_gpu_runtime_before_capture(context, config)
    assert shapes == [(1, 3, 652, 1160)]


@pytest.mark.skipif(
    not __import__("torch").cuda.is_available(), reason="CUDA/ROCm device required for GPU preprocessing",
)
@pytest.mark.parametrize("capture_size", [
    (1280, 720), (1920, 1080), (2560, 1440), (3840, 2160),
    (3440, 1440), (1080, 1920), (320, 200), (1366, 768),
])
@pytest.mark.parametrize("percent", ["100%", "85%", "75%", "50%"])
def test_quality_scale_gpu_preprocess_matches_final_pipeline_size(monkeypatch, capture_size, percent):
    import torch
    from capture.preprocess import capture_frame_to_rgb

    def no_readback(*_args, **_kwargs):
        pytest.fail("GPU preprocessing must not read back image pixels")

    monkeypatch.setattr(torch.Tensor, "cpu", no_readback)
    width, height = capture_size
    raw = torch.empty((height, width, 4), dtype=torch.uint8, device="cuda")
    raw[:] = torch.tensor([8, 64, 240, 255], dtype=torch.uint8, device="cuda")
    target = _resolve_pipeline_render_size(capture_size, RenderSizeConfig(scale_factor=percent))
    rgb = capture_frame_to_rgb(raw, target, device="cuda", output="tensor")
    assert rgb.is_cuda and tuple(rgb.shape) == (3, target[1], target[0])
    from capture.preprocess import prepare_rgb_for_stereo_runtime

    runtime_rgb = prepare_rgb_for_stereo_runtime(rgb, device="cuda")
    assert runtime_rgb.is_cuda and tuple(runtime_rgb.shape) == (1, 3, target[1], target[0])
    expected_rgb = torch.tensor([240, 64, 8], dtype=torch.float32, device="cuda").view(1, 3, 1, 1) / 255.0
    assert torch.allclose(runtime_rgb, expected_rgb.expand_as(runtime_rgb), atol=1e-6, rtol=0.0)


@pytest.mark.parametrize("older_complete", [False, True])
def test_ordered_media_pending_queue_keeps_oldest_identity(monkeypatch, older_complete):
    older = SimpleNamespace(cuda_ready_event=SimpleNamespace(ready=older_complete))
    newest = SimpleNamespace(cuda_ready_event=SimpleNamespace(ready=True))
    monkeypatch.setattr(pipeline_module, "_cuda_event_ready", lambda event, **kwargs: event.ready)
    loop = RuntimePipelineLoop.__new__(RuntimePipelineLoop)
    raw_q = queue.Queue(maxsize=1)
    raw_q._d2s_ordered = True
    loop.context = SimpleNamespace(runtime_q=raw_q)
    loop._pending_runtime_items = [(older,), (newest,)]
    loop._pending_depth_limit = lambda: 1
    published = []
    loop._publish_runtime_item = published.append
    assert loop._publish_ready_pending_items() == int(older_complete)
    assert published == ([(older,)] if older_complete else [])
    assert (newest,) in loop._pending_runtime_items
    if not older_complete:
        assert loop._pending_runtime_items == [(older,), (newest,)]
        older.cuda_ready_event.ready = True
        assert loop._publish_ready_pending_items() == 1
        assert published == [(older,)]
    assert loop._publish_ready_pending_items() == 1
    assert published[-1] == (newest,)
    assert loop._pending_runtime_items == []


def test_running_depth_job_leaves_the_next_frame_queued(monkeypatch):
    """A frame taken while every depth slot is busy is discarded, halving 120 fps media."""
    from stereo_runtime import pipeline

    shutdown = threading.Event()
    raw_q = queue.Queue()
    raw_q.put("next frame")
    loop = RuntimePipelineLoop(SimpleNamespace(
        run_mode="Viewer",
        shutdown_event=shutdown,
        raw_q=raw_q,
        runtime_q=queue.Queue(),
        is_hard_idle=lambda: False,
        is_source_paused=lambda: False,
        log_source_health=lambda: None,
        source_stat_inc=lambda *_args, **_kwargs: None,
    ))
    running = SimpleNamespace(done=lambda: False)
    loop._parallel_depth_scheduler = SimpleNamespace(
        pending=[SimpleNamespace(future=running)], close=lambda: None
    )
    loop._pending_depth_limit = lambda: 1
    waits = []

    def wait(futures, timeout):
        waits.append(futures)
        shutdown.set()

    monkeypatch.setattr(pipeline, "wait_futures", wait)

    loop.run()

    assert waits == [(running,)]
    assert raw_q.qsize() == 1
