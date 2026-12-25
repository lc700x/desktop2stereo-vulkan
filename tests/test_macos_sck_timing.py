import pytest
from types import SimpleNamespace

pytest.importorskip("ScreenCaptureKit")
from CoreMedia import CMTimeGetSeconds

from capture.backends import macos_screencapturekit as sck


@pytest.mark.parametrize(
    "fps,refresh,expected",
    [
        (60, 60, 0.0),
        (60, 59.94, 0.0),
        (120, 60, 0.0),
        (30, 60, 1 / 30),
        (60, 120, 1 / 60),
        (59, 59.94, 1 / 59),
        (60, 0, 1 / 60),
    ],
)
def test_sck_uses_native_clock_only_when_target_covers_display(fps, refresh, expected):
    source = sck.DesktopGrabber.__new__(sck.DesktopGrabber)
    source._source_refresh_hz = lambda: refresh

    assert CMTimeGetSeconds(source._minimum_frame_interval(fps)) == pytest.approx(expected)


def test_sck_rate_update_switches_between_native_and_capped_clock(monkeypatch):
    settings = {}

    class Configuration:
        @classmethod
        def alloc(cls):
            return cls()

        def init(self):
            return self

        def setWidth_(self, value):
            settings["width"] = value

        def setHeight_(self, value):
            settings["height"] = value

        def setShowsCursor_(self, value):
            settings["cursor"] = value

        def setPixelFormat_(self, value):
            settings["format"] = value

        def setQueueDepth_(self, value):
            settings["queue"] = value

        def setMinimumFrameInterval_(self, value):
            settings["interval"] = CMTimeGetSeconds(value)

    monkeypatch.setattr(sck.SCK, "SCStreamConfiguration", Configuration)
    source = sck.DesktopGrabber.__new__(sck.DesktopGrabber)
    source.width, source.height, source.with_cursor = 1920, 1080, True
    source.fps = source._last_fps_update_request = 30
    target = [60]
    source._fps_provider = lambda: target[0]
    source._source_refresh_hz = lambda: 60
    source._fps_update_error_logged = False
    source._stream = type(
        "Stream",
        (),
        {
            "updateConfiguration_completionHandler_": (
                lambda self, config, done: done(None)
            ),
        },
    )()

    source._sync_capture_fps()
    assert source.fps == 60
    assert settings["interval"] == 0.0
    target[0] = 30
    source._sync_capture_fps()
    assert source.fps == 30
    assert settings["interval"] == pytest.approx(1 / 30)


def test_sck_uses_display_ceiling_for_variable_refresh_screens(monkeypatch):
    import Quartz

    source = sck.DesktopGrabber.__new__(sck.DesktopGrabber)
    source._display = SimpleNamespace(displayID=lambda: 1)
    monkeypatch.setattr(Quartz, "CGDisplayCopyDisplayMode", lambda _: object())
    monkeypatch.setattr(Quartz, "CGDisplayModeGetRefreshRate", lambda _: 60.0)
    screen = SimpleNamespace(
        deviceDescription=lambda: {"NSScreenNumber": 1},
        maximumFramesPerSecond=lambda: 120,
    )
    monkeypatch.setattr(sck, "NSScreen", SimpleNamespace(screens=lambda: [screen]))

    assert source._source_refresh_hz() == 120
    assert CMTimeGetSeconds(source._minimum_frame_interval(60)) == pytest.approx(1 / 60)


@pytest.mark.parametrize("native_consumer", [False, True])
def test_sck_callback_copies_to_host_only_without_a_native_consumer(monkeypatch, native_consumer):
    if sck._get_metal_device() is None or sck._get_cv_metal_cache() is None:
        pytest.skip("Metal is unavailable")
    error, pixel_buffer = sck.CV.CVPixelBufferCreate(
        None,
        64,
        32,
        sck.CV.kCVPixelFormatType_32BGRA,
        {sck.CV.kCVPixelBufferMetalCompatibilityKey: True, sck.CV.kCVPixelBufferIOSurfacePropertiesKey: {}},
        None,
    )
    assert error == 0
    monkeypatch.setattr(sck, "CMSampleBufferGetImageBuffer", lambda _sample: pixel_buffer)
    # The other sample-buffer calls must not see the fake sample: it is not a CMSampleBuffer.
    monkeypatch.setattr(sck, "CMSampleBufferGetPresentationTimeStamp", lambda _sample: None)
    monkeypatch.setattr(sck, "CMSampleBufferGetSampleAttachmentsArray", lambda _sample, _create: None)
    monkeypatch.delenv("D2S_SCK_NATIVE_ONLY", raising=False)
    monkeypatch.delenv("D2S_SCK_ZEROCOPY_TEX", raising=False)
    receiver = sck._SCKFrameReceiver.alloc().init()
    if native_consumer:
        assert receiver.take_latest_zero_copy() is None

    receiver.stream_didOutputSampleBuffer_ofType_(None, object(), 0)

    assert receiver.frame_count == 1
    assert (receiver._latest_frame is None) is native_consumer
    owned = receiver.take_latest_zero_copy()
    assert owned is not None and owned.mtl_texture() is not None
    assert owned.to_cpu_frame().shape == (32, 64, 4)
    owned.release()
