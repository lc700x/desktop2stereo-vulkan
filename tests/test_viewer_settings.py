import pytest
from stereo_runtime.render_size import RenderSizePolicy
from utils.display_info import DisplayInfo
from viewer.settings import resolve_viewer_settings

BASE_SETTINGS = {
    "Run Mode": "Local Viewer",
    "Monitor Index": 1,
    "Display Mode": "Half-SBS",
    "Stereo Output": None,
    "Processing Resolution": "Auto",
    "Capture Mode": "Monitor",
    "Window Title": "",
    "Target FPS": 60,
    "Stream Target FPS": 30,
    "Language": "EN",
    "Show FPS": False,
    "Depth Strength": 0.5,
    "Convergence": 0.5,
    "Fill 16:9": True,
    "Upscaler": "Off",
    "Upscaler Sharpness": 0.35,
    "Controller Model": "PICO",
    "Environment Model": "None",
    "XR Preview Window": False,
}


@pytest.fixture(autouse=True)
def mock_display_enumeration(monkeypatch):
    from gui import capture_sources
    from utils import display_info

    displays = [
        DisplayInfo(1, 1, 0, 0, 1920, 1080, stable_id="display-1", is_primary=True),
        DisplayInfo(2, 2, 1920, 0, 1920, 1080, stable_id="display-2"),
    ]
    monkeypatch.setattr(display_info, "enumerate_displays", lambda: displays)
    monkeypatch.setattr(capture_sources, "get_primary_monitor_index", lambda: 1)
    return displays


def test_local_viewer_fps_is_not_limited_by_stream_calibration():
    resolved = resolve_viewer_settings(dict(BASE_SETTINGS, VSync=False))

    assert resolved.target_fps == 60
    assert resolved.fps == 60


def test_desktop_auto_capture_fps_uses_detected_refresh(monkeypatch):
    import viewer.settings as viewer_settings

    monkeypatch.setattr(viewer_settings, "get_fps", lambda *_args: 120)
    settings = dict(BASE_SETTINGS, VSync=False, **{"Target FPS": 0})

    resolved = resolve_viewer_settings(settings)

    assert resolved.target_fps == 120
    assert resolved.fps == 120


def test_explicit_desktop_capture_fps_can_exceed_detected_refresh(monkeypatch):
    import viewer.settings as viewer_settings

    monkeypatch.setattr(viewer_settings, "get_fps", lambda *_args: 60)
    settings = dict(BASE_SETTINGS, VSync=False, **{"Target FPS": 144})

    resolved = resolve_viewer_settings(settings)

    assert resolved.target_fps == 144
    assert resolved.fps == 144


def test_network_stream_uses_its_mode_scoped_target_fps():
    settings = dict(BASE_SETTINGS, VSync=False, **{"Run Mode": "RTMP Streamer"})

    resolved = resolve_viewer_settings(settings)

    assert resolved.target_fps == 30
    assert resolved.fps == 30


def test_4k_network_stream_auto_fps_uses_detected_refresh_rate(monkeypatch):
    from utils import display_info
    import viewer.settings as viewer_settings

    monkeypatch.setattr(
        display_info,
        "enumerate_displays",
        lambda: [
            DisplayInfo(
                1, 1, 0, 0, 3840, 2160, stable_id="4k-display", is_primary=True
            )
        ],
    )
    monkeypatch.setattr(viewer_settings, "get_fps", lambda *_args: 120)
    settings = dict(
        BASE_SETTINGS,
        VSync=False,
        **{
            "Run Mode": "Moonlight Streamer",
            "Processing Resolution": "3840x2160",
            "Target FPS": 0,
            "Stream Target FPS": 0,
        },
    )

    resolved = resolve_viewer_settings(settings)

    assert resolved.target_fps == 120
    assert resolved.fps == 120


def test_media_auto_fps_uses_native_source_ceiling_not_display_refresh(monkeypatch):
    import viewer.settings as viewer_settings

    monkeypatch.setattr(viewer_settings, "get_fps", lambda *_args: 60)
    settings = dict(
        BASE_SETTINGS,
        VSync=False,
        **{
            "Run Mode": "OpenXR Link",
            "Capture Mode": "File",
            "Processing Resolution": "3840x2160",
            "Target FPS": 0,
        },
    )

    resolved = resolve_viewer_settings(settings)

    assert resolved.target_fps == 0
    assert resolved.fps == 240
    assert resolved._is_4k_default_applied is False


def test_media_mode_uses_native_source_ceiling_not_desktop_capture_target(monkeypatch):
    import viewer.settings as viewer_settings

    monkeypatch.setattr(viewer_settings, "get_fps", lambda *_args: 60)
    settings = dict(
        BASE_SETTINGS,
        VSync=False,
        **{"Capture Mode": "File", "Target FPS": 90},
    )

    resolved = resolve_viewer_settings(settings)

    assert resolved.target_fps == 90
    assert resolved.fps == 240


def test_resolve_viewer_settings_reads_vsync_key():
    settings = dict(BASE_SETTINGS, VSync=False)

    resolved = resolve_viewer_settings(settings)

    assert resolved.local_vsync is False
    assert not hasattr(resolved, "ipd")


def test_resolve_viewer_settings_requires_vsync_key():
    settings = dict(BASE_SETTINGS)

    try:
        resolve_viewer_settings(settings)
    except KeyError as exc:
        assert exc.args == ("VSync",)
    else:
        raise AssertionError("resolve_viewer_settings should require VSync")


def test_resolve_viewer_settings_resolves_xr_headset_screen_preset():
    settings = dict(BASE_SETTINGS, VSync=False, **{"XR Headset Model": "XREAL Air / Air 2 / Pro"})

    resolved = resolve_viewer_settings(settings)

    assert resolved.xr_headset_model == "XREAL Air / Air 2 / Pro"
    assert resolved.openxr_screen_distance == 4.0
    assert resolved.openxr_screen_width == 4.62


def test_resolve_viewer_settings_rebinds_saved_display_identities(monkeypatch):
    from utils import display_info

    current_displays = [
        DisplayInfo(1, 1, 0, 0, 1920, 1080, stable_id="output-id", model="Output"),
        DisplayInfo(2, 2, 1920, 0, 1920, 1080, stable_id="other-id", model="Other"),
        DisplayInfo(3, 3, 3840, 0, 3840, 2160, stable_id="input-id", model="Input"),
    ]
    monkeypatch.setattr(display_info, "enumerate_displays", lambda: current_displays)
    settings = dict(
        BASE_SETTINGS,
        VSync=False,
        **{
            "Monitor Index": 1,
            "Monitor Identity": {"stable_id": "input-id", "model": "Input"},
            "Stereo Output": 3,
            "Stereo Output Identity": {"stable_id": "output-id", "model": "Output"},
        },
    )

    resolved = resolve_viewer_settings(settings)

    assert resolved.monitor_index == 3
    assert resolved.stereo_display_index == 1
    assert resolved.stereo_display_selection is True


def test_resolve_viewer_settings_falls_back_to_primary_for_disconnected_input(monkeypatch):
    from utils import display_info

    current_displays = [
        DisplayInfo(1, 1, 0, 0, 1920, 1080, stable_id="connected-id"),
        DisplayInfo(2, 2, 1920, 0, 1920, 1080, stable_id="other-id"),
    ]
    monkeypatch.setattr(
        display_info,
        "enumerate_displays",
        lambda: current_displays,
    )
    settings = dict(
        BASE_SETTINGS,
        VSync=False,
        **{
            "Monitor Identity": {"stable_id": "disconnected-id"},
        },
    )

    resolved = resolve_viewer_settings(settings)

    assert resolved.monitor_index == 1


def test_resolve_viewer_settings_uses_first_display_when_primary_is_unavailable(monkeypatch):
    from gui import capture_sources
    from utils import display_info

    current_displays = [
        DisplayInfo(2, 1, 0, 0, 1920, 1080, stable_id="connected-id"),
        DisplayInfo(3, 2, 1920, 0, 1920, 1080, stable_id="other-id"),
    ]
    monkeypatch.setattr(display_info, "enumerate_displays", lambda: current_displays)
    monkeypatch.setattr(capture_sources, "get_primary_monitor_index", lambda: 1)
    settings = dict(
        BASE_SETTINGS,
        VSync=False,
        **{
            "Monitor Index": 99,
            "Monitor Identity": {"stable_id": "disconnected-id"},
        },
    )

    resolved = resolve_viewer_settings(settings)

    assert resolved.monitor_index == 2


def test_resolve_viewer_settings_falls_back_to_input_for_disconnected_output(monkeypatch):
    from utils import display_info

    current_displays = [
        DisplayInfo(1, 1, 0, 0, 1920, 1080, stable_id="primary-id"),
        DisplayInfo(2, 2, 1920, 0, 1920, 1080, stable_id="input-id"),
    ]
    monkeypatch.setattr(display_info, "enumerate_displays", lambda: current_displays)
    settings = dict(
        BASE_SETTINGS,
        VSync=False,
        **{
            "Monitor Index": 1,
            "Monitor Identity": {"stable_id": "input-id"},
            "Stereo Output": 3,
            "Stereo Output Identity": {"stable_id": "disconnected-output"},
        },
    )

    resolved = resolve_viewer_settings(settings)

    assert resolved.monitor_index == 2
    assert resolved.stereo_display_index == 2
    assert resolved.stereo_display_selection is True


def test_resolve_viewer_settings_falls_back_for_invalid_numeric_indices(monkeypatch):
    settings = dict(
        BASE_SETTINGS,
        VSync=False,
        **{"Monitor Index": 99, "Stereo Output": 99},
    )

    resolved = resolve_viewer_settings(settings)

    assert resolved.monitor_index == 1
    assert resolved.stereo_display_index == 1


def test_resolve_viewer_settings_reports_when_no_system_displays_exist(monkeypatch):
    from utils import display_info

    monkeypatch.setattr(display_info, "enumerate_displays", list)

    with pytest.raises(RuntimeError, match="no system displays are available"):
        resolve_viewer_settings(dict(BASE_SETTINGS, VSync=False))


def test_resolve_viewer_settings_keeps_unset_stereo_output_unset():
    resolved = resolve_viewer_settings(dict(BASE_SETTINGS, VSync=False))

    assert resolved.stereo_display_index is None
    assert resolved.stereo_display_selection is False


@pytest.mark.parametrize(
    "display_mode",
    [
        "Half-SBS", "Full-SBS", "Half-TAB", "Full-TAB",
        "Depth Map", "Anaglyph", "Interleaved", "Mono", "Leia",
    ],
)
def test_single_windows_display_preserves_local_3d_display_mode(monkeypatch, display_mode):
    from utils import display_info

    single_display = DisplayInfo(
        1, 1, 0, 0, 1920, 1080, stable_id="display-1", is_primary=True
    )
    monkeypatch.setattr(display_info, "enumerate_displays", lambda: [single_display])
    monkeypatch.setattr("viewer.settings.platform.system", lambda: "Windows")

    monitor_capture = resolve_viewer_settings(
        dict(BASE_SETTINGS, VSync=False, **{"Display Mode": display_mode, "Stereo Output": 2})
    )
    assert monitor_capture.display_mode == display_mode
    assert monitor_capture.stereo_display_index == 1
    assert monitor_capture.stereo_display_selection is True


def test_single_windows_window_capture_does_not_enable_local_3d(monkeypatch):
    from utils import display_info

    single_display = DisplayInfo(
        1, 1, 0, 0, 1920, 1080, stable_id="display-1", is_primary=True
    )
    monkeypatch.setattr(display_info, "enumerate_displays", lambda: [single_display])
    monkeypatch.setattr("viewer.settings.platform.system", lambda: "Windows")

    window_capture = resolve_viewer_settings(
        dict(
            BASE_SETTINGS,
            VSync=False,
            **{"Capture Mode": "Window", "Display Mode": "Mono", "Stereo Output": 2},
        )
    )
    assert window_capture.stereo_display_index is None
    assert window_capture.stereo_display_selection is False


@pytest.mark.parametrize(
    "display_mode",
    [
        "Half-SBS", "Full-SBS", "Half-TAB", "Full-TAB",
        "Depth Map", "Anaglyph", "Interleaved", "Mono", "Leia",
    ],
)
def test_multi_display_same_input_and_output_preserves_display_mode(monkeypatch, display_mode):
    monkeypatch.setattr("viewer.settings.platform.system", lambda: "Windows")
    same_display = resolve_viewer_settings(
        dict(
            BASE_SETTINGS,
            VSync=False,
            **{
                "Monitor Index": 2,
                "Stereo Output": 2,
                "Display Mode": display_mode,
            },
        )
    )
    assert same_display.monitor_index == 2
    assert same_display.stereo_display_index == 2
    assert same_display.stereo_display_selection is True
    assert same_display.display_mode == display_mode

    separate_display = resolve_viewer_settings(
        dict(
            BASE_SETTINGS,
            VSync=False,
            **{
                "Monitor Index": 2,
                "Stereo Output": 1,
                "Display Mode": "Mono",
            },
        )
    )
    assert separate_display.stereo_display_index == 1
    assert separate_display.display_mode == "Mono"


def test_resolve_viewer_settings_reads_render_size_config():
    settings = dict(
        BASE_SETTINGS,
        VSync=False,
        **{
            "Render Size Policy": "scaled",
            "Render Scale": "1K / 50%",
            "Render Fixed Width": 1600,
            "Render Fixed Height": 900,
            "Render Max Pixels": 2073600,
            "Render Min Dimension": 540,
            "Render Align": 8,
        },
    )

    resolved = resolve_viewer_settings(settings)

    assert resolved.render_size_config.policy is RenderSizePolicy.SCALED
    assert resolved.render_size_config.scale_factor == "50%"
    assert resolved.render_size_config.fixed_width == 1600
    assert resolved.render_size_config.fixed_height == 900
    assert resolved.render_size_config.max_pixels == 2073600
    assert resolved.render_size_config.min_dimension == 540
    assert resolved.render_size_config.align == 8

