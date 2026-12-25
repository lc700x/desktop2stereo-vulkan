from __future__ import annotations

import pytest

from app_runtime.runtime_entry import _use_native_video_toolbox_output


@pytest.mark.parametrize(
    "os_name,run_mode,protocol,expected",
    [
        ("Darwin", "RTMP Streamer", "RTMP", True),
        ("Darwin", "RTMP Streamer", "rtmp", True),
        ("Darwin", "RTMP Streamer", " RTMP ", True),
        # Without native frames only RTMP uses the native sink.
        ("Darwin", "RTMP Streamer", "HLS", False),
        ("Darwin", "RTMP Streamer", "HLS M3U8", False),
        ("Darwin", "RTMP Streamer", "RTSP", False),
        ("Darwin", "RTMP Streamer", "WebRTC", False),
        ("Windows", "RTMP Streamer", "RTMP", False),
        ("Linux", "RTMP Streamer", "RTMP", False),
        ("Darwin", "MJPEG Streamer", "RTMP", False),
        ("Darwin", "Local Viewer", "RTMP", False),
    ],
)
def test_use_native_video_toolbox_output(os_name, run_mode, protocol, expected):
    assert _use_native_video_toolbox_output(os_name, run_mode, protocol) is expected


@pytest.mark.parametrize(
    "protocol,expected",
    [("RTMP", True), ("RTSP", True), ("WebRTC", True), ("HLS", False), ("HLS M3U8", False)],
)
def test_native_frames_enable_rtsp_and_webrtc_but_not_hls(protocol, expected):
    assert (
        _use_native_video_toolbox_output("Darwin", "RTMP Streamer", protocol, native_frames=True)
        is expected
    )
