from __future__ import annotations

import pytest

from app_runtime.runtime_entry import _use_native_video_toolbox_output


@pytest.mark.parametrize(
    "os_name,run_mode,protocol,expected",
    [
        ("Darwin", "RTMP Streamer", "RTMP", True),
        ("Darwin", "RTMP Streamer", "rtmp", True),
        ("Darwin", "RTMP Streamer", " RTMP ", True),
        # HLS/RTSP/WebRTC must keep the FFmpeg path (regression: HLS broke when
        # the RTMP-only native sink was applied to every protocol).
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
