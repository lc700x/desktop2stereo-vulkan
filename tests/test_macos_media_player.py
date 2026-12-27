from __future__ import annotations

import ctypes
import os
import statistics
import subprocess
import sys
import time
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import pytest


def _sdr_media_path() -> str:
    media_path = os.environ.get("D2S_TEST_SDR_MEDIA_PATH")
    if not media_path:
        pytest.skip("set D2S_TEST_SDR_MEDIA_PATH to an SDR test video")
    return media_path


def _pixel_bytes(frame) -> tuple[float, bytes]:
    corevideo = ctypes.CDLL(
        "/System/Library/Frameworks/CoreVideo.framework/CoreVideo"
    )
    corevideo.CVPixelBufferLockBaseAddress.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulonglong,
    ]
    corevideo.CVPixelBufferUnlockBaseAddress.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulonglong,
    ]
    corevideo.CVPixelBufferGetBaseAddress.argtypes = [ctypes.c_void_p]
    corevideo.CVPixelBufferGetBaseAddress.restype = ctypes.c_void_p
    corevideo.CVPixelBufferGetBytesPerRow.argtypes = [ctypes.c_void_p]
    corevideo.CVPixelBufferGetBytesPerRow.restype = ctypes.c_size_t
    corevideo.CVPixelBufferGetHeight.argtypes = [ctypes.c_void_p]
    corevideo.CVPixelBufferGetHeight.restype = ctypes.c_size_t
    pointer = ctypes.c_void_p(frame.pixel_buffer_pointer)
    corevideo.CVPixelBufferLockBaseAddress(pointer, 0)
    try:
        size = (
            corevideo.CVPixelBufferGetBytesPerRow(pointer)
            * corevideo.CVPixelBufferGetHeight(pointer)
        )
        payload = ctypes.string_at(
            corevideo.CVPixelBufferGetBaseAddress(pointer),
            size,
        )
    finally:
        corevideo.CVPixelBufferUnlockBaseAddress(pointer, 0)
    return float(frame.presentation_time), payload


@pytest.mark.skipif(sys.platform != "darwin", reason="AVFoundation is macOS-only")
def test_avfoundation_native_output_yields_retained_gpu_frames():
    media_path = os.environ.get("D2S_TEST_MEDIA_PATH")
    if not media_path:
        pytest.skip("set D2S_TEST_MEDIA_PATH to an HDR test video")

    from capture.native.macos_media_player import MacOSMediaPlayer

    try:
        player = MacOSMediaPlayer(media_path, hdr=True, audio_enabled=False)
    except RuntimeError as exc:
        if "hardware decoder" in str(exc).lower() or "cannot decode" in str(exc).lower():
            pytest.skip(f"hardware decoder unavailable for test media: {exc}")
        raise
    frames = []
    deadline = time.monotonic() + 4.0
    try:
        while time.monotonic() < deadline:
            try:
                frame = player.copy_frame()
            except RuntimeError as exc:
                if "hardware decoder" in str(exc).lower() or "cannot decode" in str(exc).lower():
                    pytest.skip(f"hardware decoder unavailable for test media: {exc}")
                raise
            if frame is None:
                time.sleep(0.005)
                continue
            frames.append(
                (
                    frame.presentation_time,
                    frame.resource_format,
                    frame.decode_backend,
                )
            )
            frame.release()
    finally:
        player.close()

    assert len(frames) >= 2, "VideoToolbox returned no usable GPU video frames"
    assert all(pixel_format == "P010_10Bit" for _, pixel_format, _ in frames)
    assert all(
        backend == "avfoundation-p010-iosurface"
        for _, _, backend in frames
    )
    assert all(
        after > before
        for (before, _, _), (after, _, _) in pairwise(frames)
    )


@pytest.mark.skipif(sys.platform != "darwin", reason="AVFoundation is macOS-only")
def test_hdr_reader_stays_on_the_clock_when_pulled_slower_than_the_source():
    media_path = os.environ.get("D2S_TEST_MEDIA_PATH")
    if not media_path:
        pytest.skip("set D2S_TEST_MEDIA_PATH to an HDR test video above 30 FPS")

    from capture.native.macos_media_player import MacOSMediaPlayer

    player = MacOSMediaPlayer(media_path, hdr=True, audio_enabled=False, output_size=(960, 540))
    errors = []
    try:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            frame = player.copy_frame()
            if frame is not None:
                errors.append(abs(frame.presentation_time - player.position))
                frame.release()
            time.sleep(0.05)
    finally:
        player.close()

    assert len(errors) > 20
    # Handing out every decoded frame in turn would fall further behind each call.
    assert statistics.median(errors[-20:]) <= 0.10


@pytest.mark.skipif(sys.platform != "darwin", reason="AVFoundation is macOS-only")
def test_sdr_direct_output_reaches_source_cadence_and_tracks_player_clock():
    from capture.native.macos_media_player import MacOSMediaPlayer

    expected_fps = float(os.environ.get("D2S_TEST_SDR_MEDIA_FPS", "60"))
    player = MacOSMediaPlayer(
        _sdr_media_path(),
        hdr=False,
        audio_enabled=True,
    )
    player.set_audio(0.0, True)
    first_frame = None
    first_at = None
    deadline = time.monotonic() + 5.0
    try:
        while time.monotonic() < deadline:
            frame = player.copy_frame()
            if frame is None:
                time.sleep(0.002)
                continue
            first_frame = frame.presentation_time
            first_at = time.monotonic()
            assert frame.resource_format == "BGRA8Unorm"
            assert frame.decode_backend == "avfoundation-bgra-direct"
            frame.release()
            break
        assert first_frame is not None

        frames = 0
        clock_errors = []
        start = time.monotonic()
        last_pts = first_frame
        while time.monotonic() - start < 3.0:
            frame = player.copy_frame()
            if frame is None:
                time.sleep(0.001)
                continue
            frames += 1
            last_pts = frame.presentation_time
            clock_errors.append(abs(last_pts - player.position))
            frame.release()
        elapsed = time.monotonic() - start
    finally:
        player.close()

    measured_fps = frames / elapsed
    source_speed = (last_pts - first_frame) / (time.monotonic() - first_at)
    assert measured_fps >= expected_fps * 0.90
    assert source_speed == pytest.approx(1.0, abs=0.05)
    assert statistics.median(clock_errors) <= 0.10


@pytest.mark.skipif(sys.platform != "darwin", reason="AVFoundation is macOS-only")
def test_sdr_direct_output_frame_matches_legacy_reader(monkeypatch):
    from capture.native.macos_media_player import MacOSMediaPlayer

    path = _sdr_media_path()

    def frame_at(position: float, *, direct: bool):
        if direct:
            monkeypatch.delenv("D2S_MAC_MEDIA_DIRECT", raising=False)
        else:
            monkeypatch.setenv("D2S_MAC_MEDIA_DIRECT", "0")
        player = MacOSMediaPlayer(path, hdr=False, audio_enabled=False)
        try:
            player.set_playing(False)
            player.seek(position)
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                frame = player.copy_frame()
                if frame is None:
                    time.sleep(0.002)
                    continue
                try:
                    if frame.presentation_time + 1e-4 < position:
                        continue
                    return _pixel_bytes(frame)
                finally:
                    frame.release()
            raise AssertionError(f"no frame available at {position:.3f}s")
        finally:
            player.close()

    direct_pts, direct_bytes = frame_at(2.05, direct=True)
    legacy_pts, legacy_bytes = frame_at(2.05, direct=False)

    assert direct_pts == pytest.approx(2.05, abs=1e-3)
    assert legacy_pts == pytest.approx(2.05, abs=1e-3)
    assert direct_bytes == legacy_bytes


_MKV_SECONDS = 6.0
_MKV_CLIPS = {
    # Open GOPs make most seek points CRA pictures with undecodable leading frames.
    "hevc-hdr-dts": [
        "-c:v", "libx265", "-pix_fmt", "yuv420p10le", "-tag:v", "hvc1",
        "-x265-params", "log-level=error:keyint=24:min-keyint=24:open-gop=1:bframes=4",
        "-color_primaries", "bt2020", "-color_trc", "smpte2084", "-colorspace", "bt2020nc",
        "-c:a", "dca", "-strict", "-2",
    ],
    "h264-sdr-aac": ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "24", "-bf", "3", "-c:a", "aac"],
}


@pytest.fixture(scope="module", params=sorted(_MKV_CLIPS))
def mkv_clip(request, tmp_path_factory):
    if sys.platform != "darwin":
        pytest.skip("AVFoundation is macOS-only")
    from capture.native.macos_media_player import _ffmpeg_sdk

    try:
        ffmpeg = _ffmpeg_sdk() / "bin" / "ffmpeg"
    except RuntimeError as exc:
        pytest.skip(str(exc))
    path = tmp_path_factory.mktemp("mkv") / f"{request.param}.mkv"
    result = subprocess.run(
        [
            str(ffmpeg), "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"testsrc2=size=640x360:rate=24:duration={_MKV_SECONDS}",
            "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={_MKV_SECONDS}",
            "-ac", "2", *_MKV_CLIPS[request.param], str(path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        pytest.skip(f"bundled FFmpeg cannot encode the fixture: {result.stderr[-500:]}")
    return str(path), "hdr" in request.param


def _pull(player, seconds: float, *, stop_after: int | None = None) -> list[tuple[float, float]]:
    """Return (presentation time, clock) for the frames handed out."""
    frames = []
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and len(frames) != stop_after:
        frame = player.copy_frame()
        if frame is None:
            time.sleep(0.002)
            continue
        frames.append((frame.presentation_time, player.position))
        frame.release()
    return frames


@pytest.mark.parametrize("audio_enabled", [True, False])
def test_mkv_plays_in_place_in_order_on_the_clock(mkv_clip, audio_enabled):
    from capture.native.macos_media_player import MacOSMediaPlayer

    path, hdr = mkv_clip
    directory = Path(path).parent
    before = sorted(directory.iterdir())
    player = MacOSMediaPlayer(path, hdr=hdr, audio_enabled=audio_enabled)
    try:
        player.set_audio(0.0, True)
        assert player.duration == pytest.approx(_MKV_SECONDS, abs=0.1)
        frames = _pull(player, 2.0)
    finally:
        player.close()

    assert sorted(directory.iterdir()) == before
    assert len(frames) >= 40
    assert frames[0][0] < 0.1
    assert all(after[0] > earlier[0] for earlier, after in pairwise(frames))
    assert statistics.median(abs(pts - clock) for pts, clock in frames) <= 0.10


def test_mkv_seek_pause_and_restart(mkv_clip):
    from capture.native.macos_media_player import MacOSMediaPlayer

    path, hdr = mkv_clip
    player = MacOSMediaPlayer(path, hdr=hdr, audio_enabled=True)
    try:
        player.set_audio(0.0, True)
        for target in (3.3, 1.7, 4.5):
            player.seek(target)
            frames = _pull(player, 3.0, stop_after=8)
            assert len(frames) == 8, target
            assert target - 0.001 <= frames[0][0] <= target + 0.2, target
            assert all(after[0] > earlier[0] for earlier, after in pairwise(frames))

        player.set_playing(False)
        time.sleep(0.1)
        held = player.position
        time.sleep(0.2)
        assert player.position == pytest.approx(held, abs=0.005)

        player.seek(2.5)
        paused = _pull(player, 2.0, stop_after=1)
        assert paused and paused[0][0] == pytest.approx(2.5, abs=0.05)

        # Play out the file, then restart the way the media source loops it.
        player.seek(_MKV_SECONDS - 0.4)
        player.set_playing(True)
        tail = _pull(player, 1.0)
        assert tail and tail[-1][0] > _MKV_SECONDS - 0.15
        assert player.position >= player.duration - 0.01
        player.seek(0.0)
        player.set_playing(True)
        restarted = _pull(player, 3.0, stop_after=5)
        assert len(restarted) == 5 and restarted[0][0] < 0.1
    finally:
        player.close()


@pytest.mark.skipif(sys.platform != "darwin", reason="AVFoundation is macOS-only")
def test_sdr_direct_output_seek_after_eof_starts_fresh_timeline():
    from capture.native.macos_media_player import MacOSMediaPlayer

    player = MacOSMediaPlayer(_sdr_media_path(), hdr=False, audio_enabled=False)
    try:
        duration = player.duration
        assert duration > 1.0

        # Jump near the end and play until the player reaches EOF.
        player.seek(max(0.0, duration - 0.4))
        player.set_playing(True)
        last_pts = None
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            frame = player.copy_frame()
            if frame is not None:
                last_pts = frame.presentation_time
                frame.release()
            if player.position >= duration - 0.02:
                break
            time.sleep(0.002)
        assert last_pts is not None and last_pts > duration - 1.0
        player.set_playing(False)

        # Seeking back to the start must drop stale EOF frames and deliver the
        # restarted timeline instead of discarding every low-PTS frame.
        player.seek(0.0)
        player.set_playing(True)
        new_pts: list[float] = []
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline and len(new_pts) < 5:
            frame = player.copy_frame()
            if frame is not None:
                new_pts.append(frame.presentation_time)
                frame.release()
            time.sleep(0.002)
        assert len(new_pts) >= 5
        assert new_pts[0] < 1.0
        assert new_pts[-1] < duration * 0.5
        assert all(after > before for before, after in pairwise(new_pts))
    finally:
        player.close()


def test_mac_media_holds_the_film_until_its_first_picture_is_presented():
    from capture.media import MediaCaptureSource

    calls = []
    player = SimpleNamespace(
        position=12.0,
        seek=lambda position: calls.append(("seek", position)),
        set_playing=lambda playing: calls.append(("playing", playing)),
    )
    source = MediaCaptureSource.__new__(MediaCaptureSource)
    source._macos_preroll = True
    source._macos_preroll_deadline = time.monotonic() + 60.0
    source._macos_preroll_frame_at = None

    source._service_macos_preroll(player)
    assert calls == []  # the first picture is still decoding: do not restart it

    source._macos_preroll_frame_at = time.monotonic() - 1.0
    source._service_macos_preroll(player)
    source._service_macos_preroll(player)
    assert calls == [("seek", 12.0)]

    source._macos_preroll = False  # what a reported presentation does
    source._service_macos_preroll(player)
    source._service_macos_preroll(player)
    assert calls == [("seek", 12.0), ("playing", True)]
