import ast
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from path_config import APP_ROOT, PROJECT_ROOT

ROOT = PROJECT_ROOT
RUNTIME_ENTRY = APP_ROOT / "app_runtime/runtime_entry.py"


def _load_environment_resolver():
    source = RUNTIME_ENTRY.read_text(encoding="utf-8")
    module = ast.parse(source)
    resolver = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_resolve_filament_environment_paths"
    )
    namespace = {"Path": Path, "json": json}
    exec(compile(ast.Module(body=[resolver], type_ignores=[]), str(RUNTIME_ENTRY), "exec"), namespace)
    return namespace["_resolve_filament_environment_paths"]


def test_local_viewer_uses_configured_vsync_for_media_and_desktop() -> None:
    from app_runtime.runtime_entry import _local_viewer_vsync_enabled

    assert _local_viewer_vsync_enabled(False, "File") is False
    assert _local_viewer_vsync_enabled(False, "file") is False
    assert _local_viewer_vsync_enabled(False, "Video") is False
    assert _local_viewer_vsync_enabled(False, "Image") is False
    assert _local_viewer_vsync_enabled(False, "Monitor") is False
    assert _local_viewer_vsync_enabled(True, "Window") is True


def test_local_viewer_render_size_limit_uses_selected_output_display() -> None:
    from app_runtime.runtime_entry import _resolve_local_viewer_render_size_limit

    displays = [
        SimpleNamespace(capture_index=1, width=3840, height=2160),
        SimpleNamespace(capture_index=2, width=1920, height=1080),
    ]

    assert _resolve_local_viewer_render_size_limit(
        "Local Viewer", 2, "Half-SBS", displays=displays
    ) == (1920, 1080)
    assert _resolve_local_viewer_render_size_limit(
        "Local Viewer", 2, "Full-SBS", displays=displays
    ) == (960, 1080)
    assert _resolve_local_viewer_render_size_limit(
        "Moonlight Streamer", 2, "Half-SBS", displays=displays
    ) is None


def test_openxr_capture_floor_defaults_to_base_and_allows_override(monkeypatch) -> None:
    from app_runtime.runtime_entry import _is_openxr_run_mode, _openxr_auto_capture_floor

    monkeypatch.delenv("D2S_OPENXR_CAPTURE_FLOOR", raising=False)
    monkeypatch.delenv("D2S_OPENXR_MIN_CAPTURE_FPS", raising=False)
    assert _is_openxr_run_mode("OpenXR")
    assert _is_openxr_run_mode("OpenXR Link")
    assert not _is_openxr_run_mode("Local Viewer")
    assert _openxr_auto_capture_floor(72) == 72

    monkeypatch.setenv("D2S_OPENXR_MIN_CAPTURE_FPS", "45")
    assert _openxr_auto_capture_floor(72) == 45

    monkeypatch.setenv("D2S_OPENXR_CAPTURE_FLOOR", "0")
    assert _openxr_auto_capture_floor(72) == 0


def test_openxr_capture_floor_rejects_invalid_or_oversized_values(monkeypatch) -> None:
    from app_runtime.runtime_entry import _openxr_auto_capture_floor

    monkeypatch.delenv("D2S_OPENXR_CAPTURE_FLOOR", raising=False)
    monkeypatch.setenv("D2S_OPENXR_MIN_CAPTURE_FPS", "invalid")
    assert _openxr_auto_capture_floor(72) == 72

    monkeypatch.setenv("D2S_OPENXR_MIN_CAPTURE_FPS", "120")
    assert _openxr_auto_capture_floor(72) == 72


def test_media_capture_options_restore_saved_settings_without_gui_env(monkeypatch) -> None:
    from app_runtime.runtime_context import _media_capture_options_from_environment

    for name in (
        "D2S_MEDIA_PATH",
        "D2S_MEDIA_RESUME_POSITION",
        "D2S_MEDIA_VOLUME",
        "D2S_MEDIA_MUTED",
        "D2S_MEDIA_BROWSER_DIRECTORY",
    ):
        monkeypatch.delenv(name, raising=False)

    options = _media_capture_options_from_environment(
        "Local Viewer",
        {
            "Media Path": "F:/Videos/movie.mp4",
            "Media Playback Position": 42.5,
            "Media Volume": 0.65,
            "Media Muted": True,
            "Media Browser Directory": "F:/Videos",
        },
    )

    assert options["media_path"] == "F:/Videos/movie.mp4"
    assert options["media_resume_position"] == pytest.approx(42.5)
    assert options["media_volume"] == pytest.approx(0.65)
    assert options["media_muted"] is True
    assert options["media_browser_directory"] == "F:/Videos"


def test_macos_local_media_audio_defaults_on_and_can_be_opted_out(monkeypatch) -> None:
    from app_runtime import runtime_context

    monkeypatch.delenv("D2S_MAC_MEDIA_AUDIO", raising=False)
    monkeypatch.setattr(runtime_context.sys, "platform", "darwin")
    options = runtime_context._media_capture_options_from_environment("Local Viewer")
    assert options["media_audio_enabled"] is True

    monkeypatch.setenv("D2S_MAC_MEDIA_AUDIO", "0")
    options = runtime_context._media_capture_options_from_environment("Local Viewer")
    assert options["media_audio_enabled"] is False


def test_media_runtime_validation_rejects_empty_missing_and_directory(tmp_path):
    from app_runtime.runtime_entry import _validate_media_runtime_source

    with pytest.raises(ValueError, match="Select a media file"):
        _validate_media_runtime_source(
            {"Capture Mode": "File", "Media Path": ""}
        )
    with pytest.raises(FileNotFoundError, match="does not exist"):
        _validate_media_runtime_source(
            {"Capture Mode": "File", "Media Path": str(tmp_path / "missing.mp4")}
        )
    with pytest.raises(ValueError, match="Select a media file"):
        _validate_media_runtime_source(
            {"Capture Mode": "File", "Media Path": str(tmp_path)}
        )
    movie = tmp_path / "movie.mp4"
    movie.write_bytes(b"video")
    _validate_media_runtime_source(
        {"Capture Mode": "File", "Media Path": str(movie)}
    )


def test_viewer_media_exit_command_is_written(tmp_path: Path) -> None:
    from app_runtime.runtime_callbacks import RuntimeCallbacks

    control_path = tmp_path / "media-control.viewer"
    callbacks = RuntimeCallbacks.__new__(RuntimeCallbacks)
    callbacks.context = SimpleNamespace(
        capture_config=SimpleNamespace(
            media_viewer_control_path=str(control_path),
            media_session_id="session-1",
        )
    )

    assert callbacks.write_viewer_media_command("media_exit") is True
    assert json.loads(control_path.read_text(encoding="utf-8")) == {
        "session": "session-1",
        "revision": 0,
        "action": "media_exit",
    }


def test_stop_request_is_consumed_only_by_target_runtime(tmp_path: Path) -> None:
    from app_runtime.runtime_entry import _consume_stop_request

    request = tmp_path / "stop.request"
    request.write_text("4321", encoding="utf-8")

    assert not _consume_stop_request(str(request), expected_pid=1234)
    assert request.is_file()
    assert _consume_stop_request(str(request), expected_pid=4321)
    assert not request.exists()


def test_stop_request_watcher_sets_runtime_event(tmp_path: Path) -> None:
    import threading

    from app_runtime.runtime_entry import _watch_stop_request

    request = tmp_path / "stop.request"
    stopped = threading.Event()
    watcher = threading.Thread(
        target=_watch_stop_request,
        kwargs={
            "stop_request_path": str(request),
            "expected_pid": 4321,
            "stop_event": stopped,
            "poll_interval": 0.01,
        },
    )
    watcher.start()
    request.write_text("4321", encoding="utf-8")
    watcher.join(timeout=1.0)

    assert stopped.is_set()
    assert not watcher.is_alive()
    assert not request.exists()


def test_rocm_aotriton_is_enabled_only_for_amd_when_unset(monkeypatch) -> None:
    from app_runtime.runtime_context import _configure_rocm_attention

    monkeypatch.delenv("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", raising=False)
    monkeypatch.delenv("D2S_ROCM_AOTRITON", raising=False)

    _configure_rocm_attention(SimpleNamespace(type="cuda"), "AMD Radeon RX 9060 XT")
    assert os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] == "1"


def test_rocm_aotriton_preserves_explicit_disable(monkeypatch) -> None:
    from app_runtime.runtime_context import _configure_rocm_attention

    monkeypatch.setenv("D2S_ROCM_AOTRITON", "0")
    monkeypatch.delenv("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", raising=False)

    _configure_rocm_attention(SimpleNamespace(type="cuda"), "AMD Radeon RX 9060 XT")
    assert "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL" not in os.environ


def test_openxr_user_stop_wins_racing_fatal_device_loss():
    from types import SimpleNamespace

    from app_runtime.runtime_entry import _openxr_runtime_exit_code

    presenter = SimpleNamespace(
        fatal_device_loss=True,
        _runtime_stop_requested=True,
    )
    assert _openxr_runtime_exit_code(presenter) == 0

    presenter._runtime_stop_requested = False
    assert _openxr_runtime_exit_code(presenter) == 77
    assert _openxr_runtime_exit_code(None) == 0


def test_legacy_streamer_normalizes_to_mjpeg() -> None:
    from utils.run_mode import normalize_run_mode, resolve_run_mode

    assert normalize_run_mode("Legacy Streamer") == "MJPEG Streamer"
    resolved = resolve_run_mode(
        "Legacy Streamer",
        os_name="Windows",
        fix_viewer_aspect=False,
        lossless_scaling_support=True,
    )
    assert resolved.run_mode == "Viewer"
    assert resolved.stream_mode == "MJPEG"


def test_legacy_gpu_streamer_normalizes_to_advanced_stream_mode() -> None:
    from utils.run_mode import normalize_run_mode, resolve_run_mode

    assert normalize_run_mode("NVIDIA Streamer") == "RTMP Streamer"
    resolved = resolve_run_mode(
        "GPU Streamer",
        os_name="Windows",
        fix_viewer_aspect=False,
        lossless_scaling_support=True,
    )
    assert resolved.run_mode == "Viewer"
    assert resolved.stream_mode == "RTMP"
    assert resolved.fix_viewer_aspect


def test_network_stream_session_policy_uses_gpu_backends_in_advanced_mode(monkeypatch) -> None:
    from streaming.stream_session import (
        NetworkStreamSessionConfig,
        is_network_stream_mode,
        resolve_network_video_backend,
        resolve_stream_audio_device,
        supports_network_calibration,
    )

    assert is_network_stream_mode("RTMP Streamer")
    assert not is_network_stream_mode("GPU Streamer")
    assert not is_network_stream_mode("MJPEG Streamer")
    assert supports_network_calibration("RTMP Streamer", "WebRTC")
    assert not supports_network_calibration("GPU Streamer", "WebRTC")
    assert not supports_network_calibration("GPU Streamer", "RTSP")
    config = NetworkStreamSessionConfig.from_settings(
        {"Stream Protocol": "WebRTC", "Streamer Port": 1122}, fps=30
    )
    assert config.port == 1122
    assert config.fps == 30
    assert resolve_stream_audio_device(
        {"Audio Capture Backend": "auto"}, os_name="Windows"
    ) == "soundcard:"
    assert resolve_stream_audio_device(
        {"Audio Capture Backend": "auto"}, os_name="Darwin"
    ) == ""
    assert resolve_stream_audio_device(
        {"Audio Capture Backend": "auto", "Stereo Mix": "BlackHole 2ch"},
        os_name="Darwin",
    ) == "soundcard:BlackHole 2ch"
    assert resolve_stream_audio_device(
        {"Audio Capture Backend": "none"}, os_name="Windows"
    ) == ""

    # Advanced Auto keeps a distinct lazy chain so vendor-native GPU encoding
    # is attempted before Vulkan. Explicit Vulkan remains unchanged.
    # The vendor chain is a Windows/CUDA/ROCm concept; pin the platform so
    # the assertions hold regardless of the host running the suite.
    monkeypatch.setattr("streaming.stream_session.sys.platform", "win32")
    nvidia_auto = resolve_network_video_backend(
        "RTMP Streamer", "auto", device_info="NVIDIA RTX 3090"
    )
    assert nvidia_auto.backend == "auto"
    assert nvidia_auto.reason.startswith(
        "Auto capability chain: NVIDIA -> Vulkan"
    )
    intel_auto = resolve_network_video_backend(
        "RTMP Streamer", "auto", device_info="Intel Arc"
    )
    assert intel_auto.backend == "auto"
    assert intel_auto.reason.startswith(
        "Auto capability chain: Intel -> Vulkan"
    )
    assert resolve_network_video_backend(
        "RTMP Streamer", "vulkan", device_info="NVIDIA RTX 3090"
    ).backend == "vulkan"
    # macOS has no vendor/Vulkan encoder: Auto must land on the FFmpeg
    # backend (VideoToolbox/libx264) instead of h264_vulkan.
    monkeypatch.setattr("streaming.stream_session.sys.platform", "darwin")
    mac_auto = resolve_network_video_backend(
        "RTMP Streamer", "auto", device_info="Apple Silicon (MPS)"
    )
    assert mac_auto.backend == "ffmpeg"
    assert "VideoToolbox" in mac_auto.reason


def test_runtime_contract_uses_fullscreen_for_same_monitor_local_output(monkeypatch) -> None:
    import app_runtime.runtime_context as runtime_context

    monkeypatch.setattr(
        runtime_context,
        "enumerate_displays",
        lambda: [object(), object()],
    )
    settings = {
        "Run Mode": "Local Viewer",
        "Capture Mode": "Monitor",
        "Monitor Index": 2,
        "Stereo Output": 2,
    }

    assert runtime_context._runtime_contract_from_settings(
        settings,
        os_name="Windows",
    ) == ("local_display", "local_fullscreen")
    assert runtime_context._runtime_contract_from_settings(
        {**settings, "Stereo Output": 1},
        os_name="Windows",
    ) == ("local_display", "local_window")


def test_single_display_local_viewer_is_excluded_from_its_monitor_capture() -> None:
    from app_runtime.runtime_entry import _exclude_local_output_from_capture

    local_monitor_capture = {"Run Mode": "Local Viewer", "Capture Mode": "Monitor"}
    assert _exclude_local_output_from_capture(
        local_monitor_capture,
        os_name="Windows",
        monitor_count=1,
    )
    assert _exclude_local_output_from_capture(
        {**local_monitor_capture, "Run Mode": "3D Monitor"},
        os_name="Windows",
        monitor_count=1,
    )
    assert not _exclude_local_output_from_capture(
        local_monitor_capture,
        os_name="Windows",
        monitor_count=2,
    )
    assert _exclude_local_output_from_capture(
        local_monitor_capture,
        os_name="Windows",
        monitor_count=2,
        input_monitor_index=2,
        output_monitor_index=2,
    )
    assert not _exclude_local_output_from_capture(
        local_monitor_capture,
        os_name="Windows",
        monitor_count=2,
        input_monitor_index=1,
        output_monitor_index=2,
    )
    assert not _exclude_local_output_from_capture(
        {**local_monitor_capture, "Capture Mode": "Window"},
        os_name="Windows",
        monitor_count=1,
    )


def test_stream_and_non_windows_outputs_remain_capturable() -> None:
    from app_runtime.runtime_entry import _exclude_local_output_from_capture

    for run_mode in ("RTMP Streamer", "MJPEG Streamer", "Legacy Streamer"):
        assert not _exclude_local_output_from_capture(
            {"Run Mode": run_mode, "Capture Mode": "Monitor"},
            os_name="Windows",
            monitor_count=1,
        )
    assert not _exclude_local_output_from_capture(
        {"Run Mode": "Local Viewer"},
        os_name="Linux",
    )


def test_same_monitor_window_exclusion_requires_monitor_capture() -> None:
    from app_runtime.runtime_entry import _should_use_monitor_window_exclusion

    settings = {"Run Mode": "Local Viewer", "Capture Mode": "Monitor"}
    assert _should_use_monitor_window_exclusion(
        settings,
        os_name="Windows",
        input_monitor_index=1,
        output_monitor_index=1,
        monitor_count=1,
    )
    assert _should_use_monitor_window_exclusion(
        settings,
        os_name="Windows",
        input_monitor_index=2,
        output_monitor_index=2,
        monitor_count=2,
    )
    assert not _should_use_monitor_window_exclusion(
        settings,
        os_name="Windows",
        input_monitor_index=1,
        output_monitor_index=2,
        monitor_count=2,
    )
    assert not _should_use_monitor_window_exclusion(
        {**settings, "Capture Mode": "Window"},
        os_name="Windows",
        input_monitor_index=1,
        output_monitor_index=1,
        monitor_count=1,
    )


def test_local_output_defaults_to_input_monitor_for_cursor_hiding() -> None:
    from app_runtime.runtime_entry import (
        _exclude_local_output_from_capture,
        _local_viewer_cursor_overlay_uses_source_uv,
        _local_viewer_cursor_passthrough,
        _resolve_local_output_monitor_index,
    )

    assert _resolve_local_output_monitor_index(2, None) == 2
    assert _resolve_local_output_monitor_index(2, 3) == 3
    assert _exclude_local_output_from_capture(
        {"Run Mode": "Local Viewer", "Capture Mode": "Monitor"},
        os_name="Windows",
        monitor_count=2,
        input_monitor_index=2,
        output_monitor_index=_resolve_local_output_monitor_index(2, None),
    )
    assert _local_viewer_cursor_passthrough(
        {"Capture Mode": "Window"},
        os_name="Windows",
        input_monitor_index=1,
        output_monitor_index=1,
        exclude_from_capture=False,
    )
    assert not _local_viewer_cursor_passthrough(
        {"Capture Mode": "Window"},
        os_name="Windows",
        input_monitor_index=1,
        output_monitor_index=2,
        exclude_from_capture=False,
    )
    assert _local_viewer_cursor_overlay_uses_source_uv(
        {"Capture Mode": "Monitor"},
        cursor_passthrough=True,
        input_monitor_index=2,
        output_monitor_index=2,
    )
    assert not _local_viewer_cursor_overlay_uses_source_uv(
        {"Capture Mode": "Video"},
        cursor_passthrough=True,
        input_monitor_index=2,
        output_monitor_index=2,
    )
    assert not _local_viewer_cursor_overlay_uses_source_uv(
        {"Capture Mode": "Window"},
        cursor_passthrough=True,
        input_monitor_index=2,
        output_monitor_index=2,
    )
    assert not _local_viewer_cursor_overlay_uses_source_uv(
        {"Capture Mode": "Monitor"},
        cursor_passthrough=True,
        input_monitor_index=1,
        output_monitor_index=2,
    )


def test_direct_stream_output_uses_uint8_nvenc_and_fps_provider() -> None:
    source = RUNTIME_ENTRY.read_text(encoding="utf-8")
    stream_branch = source[source.index("elif configured_run_mode in {"):]

    uint8_enable = source.index(
        'os.environ["D2S_RUNTIME_OUTPUT_UINT8"] = "1"'
    )
    context_create = source.index("context = create_runtime_context(")
    assert uint8_enable < context_create
    assert "prefer_nvenc=" in stream_branch
    assert "NetworkStreamSessionConfig.from_settings" in stream_branch
    assert "display_mode=stream_config.display_mode" in stream_branch
    assert "supports_network_calibration" in stream_branch
    assert '"NVIDIA" in str(DEVICE_INFO).upper()' in stream_branch
    assert "show_fps_provider=callbacks.show_fps" in stream_branch
    assert "observe_sbs_fps if adaptive_capture_rate.enabled else None" in stream_branch


def test_macos_local_viewer_selects_coreml_compute_units_by_source_type() -> None:
    source = RUNTIME_ENTRY.read_text(encoding="utf-8")
    local_viewer_branch = source[
        source.index('if configured_run_mode in {"Local Viewer", "Viewer"} and platform.system() == "Darwin":'):
        source.index("configured_target_fps = target_fps_for_run_mode(settings)")
    ]

    assert 'coreml_requested = str(settings.get("CoreML", False))' in local_viewer_branch
    assert "if coreml_requested:" in local_viewer_branch
    assert "_macos_local_viewer_coreml_compute_units(" in local_viewer_branch
    assert 'os.environ.setdefault("D2S_SCK_NATIVE_ONLY", "1")' in local_viewer_branch


def test_macos_media_playback_enables_native_coreml_io_by_default() -> None:
    source = RUNTIME_ENTRY.read_text(encoding="utf-8")
    local_viewer_branch = source[
        source.index('if configured_run_mode in {"Local Viewer", "Viewer"} and platform.system() == "Darwin":'):
        source.index("configured_target_fps = target_fps_for_run_mode(settings)")
    ]

    assert 'media_capture = str(settings.get("Capture Mode", "")).strip().casefold()' in source
    assert '"file", "video"' in source
    assert 'os.environ["D2S_COREML_NATIVE_IO"] = "1"' in local_viewer_branch
    assert 'settings["CoreML"] = True' in local_viewer_branch
    assert "_macos_local_viewer_coreml_compute_units(" in local_viewer_branch
    assert 'os.environ["D2S_MEDIA_P010_CPU"] = "0"' in local_viewer_branch
    assert 'os.environ.setdefault("D2S_MEDIA_CADENCE_ADAPTIVE", "0")' in local_viewer_branch
    assert 'os.environ["D2S_VIEWER_HOST_FRAME"] = "0" if media_capture' in local_viewer_branch
    assert 'if not media_capture:' in source


@pytest.mark.parametrize(
    ("model_name", "media_capture", "requested", "expected"),
    [
        ("DepthPro2-S", False, None, "gpu"),
        ("MoGe3-L", False, "ane", "gpu"),
        ("FlashDepth-Full", True, None, "gpu"),
        ("Distill-Any-Depth-Small", False, None, "ane"),
        ("Distill-Any-Depth-Base", True, None, "all"),
        ("Distill-Any-Depth-Base", False, "gpu", "gpu"),
    ],
)
def test_macos_local_viewer_compute_units_are_family_aware(
    model_name, media_capture, requested, expected
):
    from app_runtime.runtime_entry import _macos_local_viewer_coreml_compute_units

    actual = _macos_local_viewer_coreml_compute_units(
        {"Depth Model": model_name},
        media_capture=media_capture,
        requested=requested,
    )

    assert actual == expected


def test_macos_local_media_does_not_apply_hidden_render_downscale(monkeypatch) -> None:
    import app_runtime.runtime_entry as runtime_entry
    from stereo_runtime.render_size import RenderSizeConfig

    configured = RenderSizeConfig(scale_factor="100%")
    monkeypatch.setattr(runtime_entry.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(runtime_entry, "RENDER_SIZE_CONFIG", configured)
    monkeypatch.setenv("D2S_MEDIA_RENDER_SCALE", "50%")

    resolved = runtime_entry._resolve_local_viewer_render_size_config(
        {"Capture Mode": "File"}, "Local Viewer", SimpleNamespace(type="mps")
    )

    assert resolved is configured


def test_macos_local_viewer_defaults_to_metal_deferred_present() -> None:
    source = RUNTIME_ENTRY.read_text(encoding="utf-8")
    assert 'os.environ.get("D2S_MAC_VIEWER", "metal")' in source


def test_macos_lsfg_window_setting_targets_the_app_switcher() -> None:
    source = RUNTIME_ENTRY.read_text(encoding="utf-8")
    start = source.index("local_viewer_config = VulkanLocalViewerConfig(")
    end = source.index("cursor_passthrough=cursor_passthrough", start)
    viewer_config = source[start:end]

    assert 'show_in_app_switcher=(' in viewer_config
    assert 'OS_NAME == "Darwin"' in viewer_config
    assert 'bool(settings.get("LSFG Support", False))' in viewer_config


def test_stream_compute_units_are_not_changed_by_local_viewer_default() -> None:
    source = RUNTIME_ENTRY.read_text(encoding="utf-8")
    local_viewer_branch = source[
        source.index('if configured_run_mode in {"Local Viewer", "Viewer"} and platform.system() == "Darwin":'):
        source.index("configured_target_fps = target_fps_for_run_mode(settings)")
    ]
    stream_branch = source[
        source.index("if direct_stream_mode:"):
        source.index("configured_target_fps = target_fps_for_run_mode(settings)")
    ]

    assert "D2S_COREML_COMPUTE_UNITS" in local_viewer_branch
    assert "D2S_COREML_COMPUTE_UNITS" not in stream_branch


def test_local_viewer_legacy_source_size_requires_explicit_override(monkeypatch) -> None:
    import app_runtime.runtime_entry as runtime_entry

    monkeypatch.setattr(runtime_entry.platform, "system", lambda: "Windows")
    monkeypatch.setattr(runtime_entry, "OUTPUT_RESOLUTION", (3840, 2160))
    from stereo_runtime.render_size import RenderSizeConfig

    monkeypatch.setattr(runtime_entry, "RENDER_SIZE_CONFIG", RenderSizeConfig(scale_factor="100%"))
    monkeypatch.setenv("D2S_LOCAL_VIEWER_NATIVE_4K", "0")
    config = runtime_entry._resolve_local_viewer_render_size_config(
        {
            "Processing Resolution": "Auto",
            "Display Mode": "Half-SBS",
        },
        "Viewer",
        type("CudaDevice", (), {"type": "cuda"})(),
    )

    assert config.policy.value == "fixed"
    assert (config.fixed_width, config.fixed_height) == (1920, 1080)
    assert runtime_entry.OUTPUT_RESOLUTION == (3840, 2160)


def test_local_viewer_tensorrt_respects_native_processing_by_default(monkeypatch) -> None:
    import app_runtime.runtime_entry as runtime_entry
    import torch
    from stereo_runtime.render_size import RenderSizeConfig

    monkeypatch.setattr(runtime_entry, "RENDER_SIZE_CONFIG", RenderSizeConfig(scale_factor="100%"))
    settings = {"Processing Resolution": "Auto", "Display Mode": "Half-SBS", "TensorRT": True}
    device = type("CudaDevice", (), {"type": "cuda"})()
    monkeypatch.delenv("D2S_LOCAL_VIEWER_NATIVE_4K", raising=False)
    monkeypatch.setattr(runtime_entry.platform, "system", lambda: "Windows")
    monkeypatch.setattr(torch.version, "hip", None)
    assert runtime_entry._resolve_local_viewer_render_size_config(
        settings, "Viewer", device
    ) is runtime_entry.RENDER_SIZE_CONFIG
    monkeypatch.setenv("D2S_LOCAL_VIEWER_NATIVE_4K", "0")
    assert runtime_entry._resolve_local_viewer_render_size_config(
        settings, "Viewer", device
    ).policy.value == "fixed"


def test_local_viewer_native_4k_escape_hatch_and_macos_are_unchanged(monkeypatch) -> None:
    import app_runtime.runtime_entry as runtime_entry

    settings = {"Processing Resolution": "Auto", "Display Mode": "Half-SBS"}
    device = type("CudaDevice", (), {"type": "cuda"})()
    monkeypatch.setenv("D2S_LOCAL_VIEWER_NATIVE_4K", "1")
    assert runtime_entry._resolve_local_viewer_render_size_config(
        settings, "Viewer", device
    ) is runtime_entry.RENDER_SIZE_CONFIG
    monkeypatch.delenv("D2S_LOCAL_VIEWER_NATIVE_4K")
    monkeypatch.setattr(runtime_entry.platform, "system", lambda: "Darwin")
    assert runtime_entry._resolve_local_viewer_render_size_config(
        settings, "Viewer", device
    ) is runtime_entry.RENDER_SIZE_CONFIG


def test_openxr_starts_after_inference_load_and_first_ready_output() -> None:
    source = RUNTIME_ENTRY.read_text(encoding="utf-8")

    prepare = source.index("pipeline.prepare()")
    capture_start = source.index("capture_thread.start()")
    wait_ready = source.index(
        "_wait_for_runtime_ready(runtime_ready_event, pipeline_thread)"
    )
    presenter_create = source.index("presenter = OpenXrVulkanPresenter(")

    assert prepare < capture_start < wait_ready < presenter_create


def test_runtime_waits_for_core_workers_before_closing_stereo_runtime() -> None:
    source = RUNTIME_ENTRY.read_text(encoding="utf-8")
    cleanup = source[source.rindex("    finally:"):]

    assert "pipeline_thread.join()" in cleanup
    assert "capture_thread.join()" in cleanup
    assert "pipeline_thread.join(timeout=2.0)" not in cleanup
    assert cleanup.index("pipeline_thread.join()") < cleanup.index(
        'close = getattr(context.stereo_runtime, "close"'
    )
    first_capture_join = cleanup.index("capture_thread.join(timeout=2.0)")
    stop_capture = cleanup.index("callbacks.stop_active_capture_session()")
    assert stop_capture < first_capture_join < cleanup.index("pipeline_thread.join()")
    final_capture_join = cleanup.index("capture_thread.join()", first_capture_join + 1)
    assert first_capture_join < final_capture_join


def test_openxr_filament_screen_geometry_follows_gui_headset_model() -> None:
    from app_runtime.runtime_entry import _openxr_filament_config

    config = _openxr_filament_config(
        {
            "Environment Model": "Default",
            "XR Headset Model": "Pico 4 / 4 Ultra",
        }
    )

    assert config["filament_screen_distance"] == 20.0
    assert config["filament_screen_width"] == 23.09
    assert "headset_model" not in config
    assert "render_scale" not in config


def test_openxr_projection_config_is_separate_from_filament_config() -> None:
    from app_runtime.runtime_entry import _openxr_filament_config, _openxr_projection_config

    settings = {
        "Environment Model": "Default",
        "XR Headset Model": "Pico 4 / 4 Ultra",
        "Controller Model": "PICO",
        "Render Scale": "1K / 50%",
    }
    projection = _openxr_projection_config(settings)
    filament = _openxr_filament_config(settings)

    assert projection["headset_model"] == "Pico 4 / 4 Ultra"
    assert projection["render_scale"] == 1.0
    assert "render_scale" not in filament
    assert "headset_model" not in filament


def test_openxr_render_scale_keeps_non_4k_processing_inputs_at_native_projection_size():
    from app_runtime.runtime_entry import _resolve_openxr_render_scale

    settings = {"Render Scale": "1K / 50%"}

    assert _resolve_openxr_render_scale(settings, (1920, 1080)) == 1.0
    assert _resolve_openxr_render_scale(settings, (2560, 1440)) == 1.0
    assert _resolve_openxr_render_scale(settings, 1080) == 1.0


def test_openxr_render_scale_does_not_follow_inference_scale_for_4k_input():
    from app_runtime.runtime_entry import _resolve_openxr_render_scale

    assert _resolve_openxr_render_scale({"Render Scale": "1K / 50%"}, (3840, 2160)) == 1.0
    assert _resolve_openxr_render_scale({"Render Scale": "2K / 75%"}, 2160) == 1.0


def test_openxr_render_scale_uses_dedicated_persisted_setting(monkeypatch):
    from app_runtime.runtime_entry import _resolve_openxr_render_scale

    monkeypatch.delenv("D2S_OPENXR_RENDER_SCALE", raising=False)
    assert _resolve_openxr_render_scale({"OpenXR Render Scale": 0.5}) == 0.5
    assert _resolve_openxr_render_scale({"OpenXR Render Scale": 2.0}) == 2.0
    assert _resolve_openxr_render_scale({"OpenXR Render Scale": 8.0}) == 4.0


def test_openxr_render_resolution_is_canonical_and_accepts_percent(monkeypatch):
    from app_runtime.runtime_entry import _resolve_openxr_render_scale

    monkeypatch.delenv("D2S_OPENXR_RENDER_RESOLUTION", raising=False)
    monkeypatch.delenv("D2S_OPENXR_RENDER_SCALE", raising=False)
    assert _resolve_openxr_render_scale({"XR Render": "125%"}) == 1.25
    assert _resolve_openxr_render_scale({"XR Render": 0.5}) == 0.5
    assert _resolve_openxr_render_scale({"XR Render": "400%"}) == 4.0


def test_openxr_render_resolution_alias_is_supported():
    from app_runtime.runtime_entry import _resolve_openxr_render_scale

    assert _resolve_openxr_render_scale({"OpenXR Render Resolution": "400%"}) == 4.0


def test_openxr_render_resolution_environment_override_has_priority(monkeypatch):
    from app_runtime.runtime_entry import _resolve_openxr_render_scale

    monkeypatch.setenv("D2S_OPENXR_RENDER_RESOLUTION", "150%")
    monkeypatch.setenv("D2S_OPENXR_RENDER_SCALE", "50%")
    assert _resolve_openxr_render_scale({"XR Render": 0.75}) == 1.5


@pytest.mark.parametrize(
    ("headset_model", "expected_scale"),
    [
        ("Meta Quest 2", 1.24),
        ("Meta Quest 3", 1.24),
        ("Meta Quest 3S", 1.09),
        ("Meta Quest Pro", 1.23),
        ("Pico 4 / 4 Ultra", 1.44),
        ("Pico Neo 3", 1.25),
    ],
)
def test_openxr_headset_auto_uses_model_optimized_scale(monkeypatch, headset_model, expected_scale):
    from app_runtime.runtime_entry import _resolve_openxr_render_scale

    monkeypatch.delenv("D2S_OPENXR_RENDER_RESOLUTION", raising=False)
    monkeypatch.delenv("D2S_OPENXR_RENDER_SCALE", raising=False)
    assert _resolve_openxr_render_scale(
        {"XR Render Mode": "auto", "XR Headset Model": headset_model}
    ) == pytest.approx(expected_scale)

def test_openxr_filament_color_defaults_come_from_common_json() -> None:
    from app_runtime.runtime_entry import _openxr_filament_config

    config = _openxr_filament_config({"Environment Model": "Default"})

    assert config["filament_scene_exposure_ev"] == 2.0
    assert config["filament_skybox_brightness"] == 1.0
    assert config["filament_ambient_light_intensity_lux"] == 30000.0
    assert config["filament_controller_ambient_light_intensity_lux"] == 8000.0
    assert config["filament_controller_light_intensity_candela"] == 2000.0
    assert config["filament_controller_head_light_weight"] == 0.85
    assert config["filament_controller_top_light_weight"] == 0.6
    assert config["filament_controller_screen_light_enabled"] is True
    assert config["filament_controller_screen_light_intensity_lux"] == 500.0
    assert config["filament_controller_screen_light_sample_hz"] == 12.0
    assert config["filament_environment_screen_light_enabled"] is False
    assert config["filament_environment_screen_light_intensity_candela"] == 120.0
    assert config["filament_environment_screen_light_sample_hz"] == 12.0
    assert config["filament_glow_sample_hz"] == 30.0
    assert config["filament_glow_smoothing_seconds"] == 0.10


def test_openxr_glow_transparency_settings_are_loaded_and_legacy_opacity_migrates() -> None:
    from app_runtime.runtime_entry import _openxr_filament_config

    config = _openxr_filament_config(
        {"Environment Model": "Default", "OpenXR Glow Transparency": {"Default": 0.35}}
    )
    assert config["filament_glow_transparencies"] == {"Default": 0.35}

    legacy = _openxr_filament_config(
        {"Environment Model": "Default", "OpenXR Glow Opacity": {"Default": 0.65}}
    )
    assert legacy["filament_glow_transparencies"] == {"Default": 0.35}


def test_openxr_glow_off_yaml_boolean_is_loaded_as_explicit_off_mode() -> None:
    from app_runtime.runtime_entry import _openxr_filament_config

    config = _openxr_filament_config(
        {"Environment Model": "Default", "OpenXR Glow Modes": {"Default": False}}
    )

    assert config["filament_glow_modes"] == {"Default": "off"}


def test_openxr_environment_uses_selected_folder_and_profile_glb(tmp_path: Path) -> None:
    resolver = _load_environment_resolver()
    room = tmp_path / "xr_viewer/environments/3D_Artemis"
    room.mkdir(parents=True)
    (room / "profile.json").write_text(
        json.dumps({"glb": "environment-custom.glb"}),
        encoding="utf-8",
    )
    (room / "environment-custom.glb").write_bytes(b"glTF")

    glb_path, profile_path, panorama_path = resolver(
        {"Environment Model": "3D_Artemis"},
        tmp_path,
    )

    assert glb_path == room / "environment-custom.glb"
    assert profile_path == room / "profile.json"
    assert panorama_path is None


def test_openxr_environment_missing_profile_falls_back_to_default(
    tmp_path: Path,
) -> None:
    resolver = _load_environment_resolver()
    default = tmp_path / "xr_viewer/environments/Default"
    default.mkdir(parents=True)
    (default / "profile.json").write_text(
        json.dumps({"glb": None}),
        encoding="utf-8",
    )

    glb_path, profile_path, panorama_path = resolver(
        {"Environment Model": "MissingRoom"},
        tmp_path,
    )

    assert glb_path is None
    assert profile_path == default / "profile.json"
    assert panorama_path is None


def test_openxr_environment_without_selection_uses_default(tmp_path: Path) -> None:
    resolver = _load_environment_resolver()
    default = tmp_path / "xr_viewer/environments/Default"
    default.mkdir(parents=True)
    (default / "profile.json").write_text(
        json.dumps({"glb": None}),
        encoding="utf-8",
    )

    glb_path, profile_path, panorama_path = resolver({}, tmp_path)

    assert glb_path is None
    assert profile_path == default / "profile.json"
    assert panorama_path is None


def test_openxr_environment_resolves_hdr_panorama_image(tmp_path: Path) -> None:
    resolver = _load_environment_resolver()
    room = tmp_path / "xr_viewer/environments/hdr_room"
    room.mkdir(parents=True)
    (room / "profile.json").write_text(
        json.dumps({"environment_type": "panorama", "background": {"image": "room.hdr"}, "glb": None}),
        encoding="utf-8",
    )
    (room / "room.hdr").write_bytes(b"HDR")

    glb_path, profile_path, panorama_path = resolver(
        {"Environment Model": "hdr_room"}, tmp_path
    )

    assert glb_path is None
    assert profile_path == room / "profile.json"
    assert panorama_path == room / "room.hdr"


@pytest.mark.parametrize("is_rocm", [False, True])
@pytest.mark.parametrize("percent", ["100%", "85%", "75%", "50%"])
def test_local_quality_scale_is_not_implicitly_replaced(monkeypatch, is_rocm, percent):
    import app_runtime.runtime_entry as runtime_entry
    import torch
    from stereo_runtime.render_size import RenderSizeConfig

    monkeypatch.setattr(runtime_entry.platform, "system", lambda: "Windows")
    monkeypatch.setattr(torch.version, "hip", "7.0" if is_rocm else None)
    monkeypatch.delenv("D2S_LOCAL_VIEWER_NATIVE_4K", raising=False)
    original = RenderSizeConfig(scale_factor=percent)
    monkeypatch.setattr(runtime_entry, "RENDER_SIZE_CONFIG", original)
    result = runtime_entry._resolve_local_viewer_render_size_config(
        {"Processing Resolution": "Auto", "Display Mode": "Half-SBS"},
        "Local Viewer", SimpleNamespace(type="cuda"),
    )
    assert result is original


@pytest.mark.parametrize("platform_name", ["Windows", "Darwin"])
@pytest.mark.parametrize("run_mode", ["Local Viewer", "Viewer", "Moonlight Streamer"])
@pytest.mark.parametrize("explicit_override", [None, "0"])
def test_local_output_upscale_cap_preserves_moonlight_and_explicit_overrides(
    monkeypatch, platform_name, run_mode, explicit_override,
):
    import ast
    import os

    module = ast.parse(RUNTIME_ENTRY.read_text(encoding="utf-8"))
    run = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "run_processing_runtime")
    branch = next(node for node in run.body if isinstance(node, ast.If)
                  and any(isinstance(child, ast.Constant) and child.value == "D2S_CAP_OUTPUT_UPSCALE"
                          for child in ast.walk(node)))
    monkeypatch.delenv("D2S_CAP_OUTPUT_UPSCALE", raising=False)
    if explicit_override is not None:
        monkeypatch.setenv("D2S_CAP_OUTPUT_UPSCALE", explicit_override)
    exec(compile(ast.Module(body=[branch], type_ignores=[]), str(RUNTIME_ENTRY), "exec"), {
        "configured_run_mode": run_mode, "os": os,
        "platform": SimpleNamespace(system=lambda: platform_name),
    })
    expected = explicit_override if explicit_override is not None else (
        "1" if run_mode in {"Local Viewer", "Viewer"} else None
    )
    assert os.environ.get("D2S_CAP_OUTPUT_UPSCALE") == expected


@pytest.mark.parametrize("explicit_values", [None, {"D2S_HALF_RES_SYNTH": "1", "D2S_PREPROCESS_AT_SYNTH_SCALE": "1"}])
def test_macos_local_viewer_keeps_processing_size_without_hidden_upscale(monkeypatch, explicit_values):
    import ast
    import os

    module = ast.parse(RUNTIME_ENTRY.read_text(encoding="utf-8"))
    run = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == "run_processing_runtime"
    )
    branch = next(
        node
        for node in run.body
        if isinstance(node, ast.If)
        and any(
            isinstance(child, ast.Constant) and child.value == "D2S_HALF_RES_SYNTH"
            for child in ast.walk(node)
        )
    )
    monkeypatch.setattr(os, "environ", os.environ)
    monkeypatch.delenv("D2S_HALF_RES_SYNTH", raising=False)
    monkeypatch.delenv("D2S_PREPROCESS_AT_SYNTH_SCALE", raising=False)
    if explicit_values:
        for key, value in explicit_values.items():
            monkeypatch.setenv(key, value)

    exec(
        compile(ast.Module(body=[branch], type_ignores=[]), str(RUNTIME_ENTRY), "exec"),
        {
            "configured_run_mode": "Local Viewer",
            "os": os,
            "platform": SimpleNamespace(system=lambda: "Darwin"),
            "settings": {},
        },
    )

    expected = explicit_values or {
        "D2S_HALF_RES_SYNTH": "0",
        "D2S_PREPROCESS_AT_SYNTH_SCALE": "0",
    }
    for key, value in expected.items():
        assert os.environ.get(key) == value


@pytest.mark.parametrize(
    ("run_mode", "resume_position", "expected_position", "audio_enabled"),
    [
        ("Local Viewer", "12.5", 12.5, True),
        ("MJPEG Streamer", "12.5", 12.5, False),
        ("Local Viewer", "not-a-number", 0.0, True),
    ],
)
def test_runtime_context_wires_media_environment_into_capture_config(
    monkeypatch, tmp_path, run_mode, resume_position, expected_position, audio_enabled
):
    import threading
    from types import SimpleNamespace

    import app_runtime.runtime_context as runtime_context

    render_size_config = runtime_context.RenderSizeConfig()

    class FakeStereoRuntime:
        def __init__(self, config):
            self.config = config

        def configure_stereo(self, *_args, **_kwargs):
            pass

    class FakeOpenXRState:
        def __init__(self, **_kwargs):
            self.source_active = threading.Event()
            self.render_active = threading.Event()
            self.wait_idle_active = threading.Event()

    monkeypatch.setattr(
        runtime_context,
        "runtime_config_from_d2s_settings",
        lambda *_args, **_kwargs: SimpleNamespace(mode="auto", stereo_preset=None),
    )
    monkeypatch.setattr(runtime_context, "StereoRuntime", FakeStereoRuntime)
    monkeypatch.setattr(runtime_context, "stereo_config_from_runtime", lambda _config: None)
    monkeypatch.setattr(runtime_context, "OpenXRStateController", FakeOpenXRState)
    monkeypatch.setattr(runtime_context, "SourceHealth", lambda **_kwargs: None)
    monkeypatch.setattr(runtime_context, "StereoHotReloader", lambda **_kwargs: None)
    monkeypatch.setattr(runtime_context, "StereoWarmupTracker", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(runtime_context, "StereoRuntimeLogger", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(runtime_context, "FPSBreakdown", lambda **_kwargs: None)

    expected_values = {
        "D2S_MEDIA_PATH": str(tmp_path / "movie.mkv"),
        "D2S_MEDIA_CONTROL_PATH": str(tmp_path / "control.json"),
        "D2S_MEDIA_STATE_PATH": str(tmp_path / "state.json"),
        "D2S_MEDIA_SESSION_ID": "session-123",
        "D2S_MEDIA_RESUME_POSITION": resume_position,
    }
    for name, value in expected_values.items():
        monkeypatch.setenv(name, value)

    context = runtime_context.create_runtime_context(
        file_path=str(tmp_path / "main.py"),
        settings={"Run Mode": run_mode},
        cache_path=str(tmp_path / "models"),
        device=SimpleNamespace(type="cpu"),
        device_info="CPU",
        output_resolution=(1920, 1080),
        render_size_config=render_size_config,
        fps=60,
        window_title="",
        capture_mode="Video",
        monitor_index=1,
        capture_tool="",
        os_name="Linux",
        run_mode=run_mode,
        depth_strength=1.0,
        convergence=0.5,
    )
    config = context.capture_config

    assert config.media_path == expected_values["D2S_MEDIA_PATH"]
    assert config.media_control_path == f"{expected_values['D2S_MEDIA_CONTROL_PATH']}.openxr"
    assert config.media_gui_control_path == expected_values["D2S_MEDIA_CONTROL_PATH"]
    assert config.media_state_path == expected_values["D2S_MEDIA_STATE_PATH"]
    assert config.media_session_id == expected_values["D2S_MEDIA_SESSION_ID"]
    assert config.media_resume_position == expected_position
    assert config.media_audio_enabled is audio_enabled
    assert config.render_size_config is render_size_config



def test_openxr_room_settings_load_per_environment_overrides() -> None:
    from app_runtime.runtime_entry import _openxr_filament_config

    states = {"Default": {"seat_index": 1, "seat_height": 0.5}}
    config = _openxr_filament_config({
        "Environment Model": "Default",
        "OpenXR Room Settings": states,
    })

    assert config["filament_room_states"] == states


def test_media_capture_options_derive_stable_recent_history_path(
    monkeypatch, tmp_path: Path
) -> None:
    from app_runtime.runtime_context import _media_capture_options_from_environment

    state_path = tmp_path / "media-session.state.json"
    monkeypatch.setenv("D2S_MEDIA_STATE_PATH", str(state_path))
    monkeypatch.delenv("D2S_MEDIA_HISTORY_PATH", raising=False)

    options = _media_capture_options_from_environment(
        "Local Viewer",
        {"Media Path": "F:/Videos/movie.mp4"},
    )

    assert options["media_history_path"] == str(tmp_path / "media-recent.json")



@pytest.mark.parametrize("mode, expected", [
    ("OpenXR", True), ("OpenXR Link", True), ("Viewer", True), ("Local Viewer", True),
    ("RTMP Streamer", False), ("Moonlight Streamer", False), ("MJPEG Streamer", False),
])
def test_media_presentation_audio_sync_is_enabled_only_for_measured_viewers(mode, expected):
    from app_runtime.runtime_context import _media_capture_options_from_environment

    options = _media_capture_options_from_environment(mode)
    assert options["media_presentation_sync"] is expected


@pytest.mark.parametrize("configured_mode, expected", [
    ("Local Viewer", True),
    ("3D Monitor", True),
    ("OpenXR Link", True),
    ("Moonlight Streamer", False),
    ("RTMP Streamer", False),
    ("MJPEG Streamer", False),
])
def test_canonical_viewer_contract_uses_configured_streamer_sync_policy(configured_mode, expected):
    from app_runtime.runtime_context import _media_capture_options_from_environment

    # Runtime setup passes canonical "Viewer" for local viewer and every
    # streamer; the configured Run Mode must still decide presentation sync.
    options = _media_capture_options_from_environment(
        "Viewer", {"Run Mode": configured_mode}
    )
    assert options["media_presentation_sync"] is expected


def test_mjpeg_streamer_disables_media_audio_under_canonical_viewer_contract():
    from app_runtime.runtime_context import _media_capture_options_from_environment

    options = _media_capture_options_from_environment(
        "Viewer", {"Run Mode": "MJPEG Streamer"}
    )
    assert options["media_audio_enabled"] is False
