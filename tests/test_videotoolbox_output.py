from __future__ import annotations

import queue
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from streaming.direct_sbs import DirectSbsOutputConsumer
from streaming.nvidia_encoder import H264MpegTsTimestampMuxer
from streaming.videotoolbox_output import VideoToolboxDirectSbsOutput, _NativeSubmission


def _bare_output() -> VideoToolboxDirectSbsOutput:
    output = object.__new__(VideoToolboxDirectSbsOutput)
    output._submission_queue = queue.Queue(maxsize=1)
    output._worker_stop = threading.Event()
    output._worker = None
    output._worker_lock = threading.Lock()
    output._resource_lock = threading.Lock()
    output._write_lock = threading.RLock()
    output._encoder = None
    output._muxer = None
    output._timestamp_muxer = None
    output._encoded_size = None
    output._encoded_frame_index = 0
    output._video_started = None
    output._video_pts = -1
    output.fps = 30
    output._force_keyframe = True
    output._last_idr_at = 0.0
    output.ffmpeg_process = None
    output._metrics_started = 0.0
    output._metrics_encoded = 0
    output._metrics_sent = 0
    output._metrics_dropped = 0
    output._metrics_encode_ms = 0.0
    output._metrics_send_ms = 0.0
    output._default_target_size = None
    output._calibration_controller = None
    return output


def test_native_rtmp_submission_transfers_ownership_without_cpu_pack(monkeypatch):
    class NativeFrame:
        released = False

        def pack(self, *_args, **_kwargs):
            raise AssertionError("native RTMP must not pack pixels on the host")

        def release(self):
            self.released = True

    output = _bare_output()
    submissions = []
    monkeypatch.setattr(output, "_ensure_worker", lambda: None)
    monkeypatch.setattr(output, "_enqueue", submissions.append)
    result = SimpleNamespace(
        native_stream_frame=NativeFrame(),
        output_display_size=(1920, 1080),
        output_format="half_sbs",
    )

    output.submit_runtime_result(result, 1.25)

    assert result.native_stream_frame is None
    assert len(submissions) == 1
    assert submissions[0].target_size == (1920, 1080)
    assert submissions[0].capture_timestamp_ns == 1_250_000_000
    assert submissions[0].native_frame.released is False


def test_native_rtmp_worker_writes_timestamped_access_unit_and_releases_frame():
    class NativeFrame:
        released = False

        def pack(self, *_args, **_kwargs):
            raise AssertionError("native RTMP must not pack pixels on the host")

        def release(self):
            self.released = True

    class Encoder:
        def __init__(self):
            self.calls = []

        def encode_native_frame(self, frame, **kwargs):
            self.calls.append((frame, kwargs))
            return {"data": b"\x00\x00\x00\x01\x65encoded", "idr": True}

    class Stdin:
        def __init__(self):
            self.data = bytearray()

        def write(self, payload):
            self.data.extend(payload)

        def flush(self):
            pass

    stdin = Stdin()
    output = _bare_output()
    output._encoder = Encoder()
    output._muxer = SimpleNamespace(stdin=stdin)
    output._timestamp_muxer = H264MpegTsTimestampMuxer(fps=30, codec="h264")
    output._encoded_size = (1920, 1080)
    frame = NativeFrame()

    output._process_submission(
        _NativeSubmission(
            native_frame=frame,
            output_format="half_sbs",
            target_size=(1920, 1080),
            capture_timestamp_ns=1,
            force_keyframe=True,
        )
    )

    assert frame.released
    assert output._encoder.calls[0][1] == {
        "output_format": "half_sbs",
        "frame_index": 0,
        "force_keyframe": True,
    }
    assert b"\x00\x00\x00\x01\x65encoded" in stdin.data
    assert output._encoded_frame_index == 1
    assert output._force_keyframe is False


def test_mpegts_muxer_marks_hevc_stream_type():
    pmt = H264MpegTsTimestampMuxer(fps=30, codec="hevc")._pmt()
    assert b"\x24" in pmt
    assert b"\x1b" not in pmt


def test_mpegts_muxer_sets_pes_pts_flags():
    """PES must advertise the PTS it carries, else FFmpeg drops timestamps."""

    muxer = H264MpegTsTimestampMuxer(fps=30, codec="h264")
    data = muxer.wrap(
        SimpleNamespace(data=b"\x00\x00\x00\x01\x65payload", pts=3, dts=3, duration=1)
    )
    pes = data.find(b"\x00\x00\x01\xe0")
    assert pes != -1
    # flags1=0x80 ('10'), flags2=0x80 (PTS only), PES_header_data_length=5
    assert data[pes + 6 : pes + 9] == bytes([0x80, 0x80, 0x05])
    # pts90 = 3 * 90000 // 30 = 9000
    assert data[pes + 9] == 0x21  # '0010' + (9000 >> 30)<<1 | 1


def test_native_sink_repeats_the_last_picture_while_the_source_is_still():
    repeated = []
    written = []

    class Encoder:
        def repeat_last_frame(self, *, frame_index, force_keyframe):
            repeated.append(frame_index)
            if len(repeated) == 2:
                output._worker_stop.set()
            return {"data": b"picture"}

        def close(self):
            pass

    output = _bare_output()
    output._encoder = Encoder()
    output._muxer = SimpleNamespace(
        stdin=SimpleNamespace(write=written.append, flush=lambda: None)
    )
    output._timestamp_muxer = SimpleNamespace(wrap=lambda packet: packet.data)
    output._metrics_started = time.monotonic()

    output._repeat_last_frame()  # nothing has been encoded yet
    assert repeated == []

    output._encoded_frame_index = 1
    output._run_worker()

    assert repeated == [1, 2]
    assert written == [b"picture", b"picture"]


def test_native_rtmp_muxer_command_uses_pipe_safe_probesize_and_aac_audio():
    output = _bare_output()
    output.ffmpeg_path = Path("ffmpeg")
    output.stream_key = "live"
    output.protocol = "RTMP"
    output.port = 1935
    output._audio_input_args = lambda: ["-f", "avfoundation", "-i", ":0"]
    output._audio_filter_graph = lambda **_: "aresample=async=1"

    command = output._muxer_command(1920, 1080, "h264")

    assert command[command.index("-probesize") + 1] == "32768"
    assert "aac" in command
    assert "libopus" not in command


def test_native_muxer_stamps_video_and_audio_from_one_clock():
    output = _bare_output()
    output.ffmpeg_path = Path("ffmpeg")
    output.stream_key = "live"
    output.protocol = "RTMP"
    output.port = 1935
    output.os_name = "Darwin"
    output.audio_delay = 0.25
    output._audio_input_args = lambda: ["-f", "avfoundation", "-i", ":0"]

    command = output._muxer_command(1920, 1080, "h264")

    clock = ["-use_wallclock_as_timestamps", "1"]
    video_input = command.index("pipe:0")
    audio_input = command.index(":0")
    assert "-copyts" in command[:video_input]
    assert command[: video_input - 3][-2:] == clock
    assert command[video_input + 1 : audio_input].count("-use_wallclock_as_timestamps") == 1
    # The absolute audio clock keeps the configured delay, and RTMP output restarts at zero.
    assert command[command.index("-af") + 1] == "asetpts=PTS+250000/(1000000*TB),aresample=async=1"
    assert float(command[command.index("-output_ts_offset") + 1]) < 0


def test_native_rtmp_muxer_command_is_video_only_without_audio():
    output = _bare_output()
    output.ffmpeg_path = Path("ffmpeg")
    output.stream_key = "live"
    output.protocol = "RTMP"
    output.port = 1935
    output._audio_input_args = list
    output._audio_filter_graph = lambda **_: "anull"

    command = output._muxer_command(1920, 1080, "h264")

    assert "-an" in command
    assert "aac" not in command
    assert "-copyts" not in command


def test_consumer_paces_before_native_sink_submission():
    class NativeFrame:
        released = False

        def release(self):
            self.released = True

    shutdown = threading.Event()

    class Output:
        def __init__(self):
            self.submitted = 0

        def should_submit_frame(self, _now):
            shutdown.set()
            return False

        def submit_runtime_result(self, *_args, **_kwargs):
            self.submitted += 1

    native = NativeFrame()
    output = Output()
    consumer = DirectSbsOutputConsumer(
        runtime_q=queue.Queue(),
        shutdown_event=shutdown,
        output=output,
        source_stat_inc=lambda *_args, **_kwargs: None,
    )
    consumer.runtime_q.put(
        (
            SimpleNamespace(native_stream_frame=native),
            1.0,
        )
    )
    consumer.run()

    assert native.released
    assert output.submitted == 0


def test_native_rtmp_submission_honors_consumer_target_size(monkeypatch):
    """The consumer always passes ``target_size``; the sink must accept it.

    Regression for ``TypeError: submit_runtime_result() got an unexpected
    keyword argument 'target_size'``: the encoded canvas must be the transport
    size the consumer negotiates (e.g. 1920x1080), not the native capture
    resolution reported by ``output_display_size`` (e.g. 3840x2160).
    """

    class NativeFrame:
        released = False

        def pack(self, *_args, **_kwargs):
            raise AssertionError("native RTMP must not pack pixels on the host")

        def release(self):
            self.released = True

    output = _bare_output()
    submissions = []
    monkeypatch.setattr(output, "_ensure_worker", lambda: None)
    monkeypatch.setattr(output, "_enqueue", submissions.append)
    result = SimpleNamespace(
        native_stream_frame=NativeFrame(),
        output_display_size=(3840, 2160),
        output_format="half_sbs",
    )

    output.submit_runtime_result(result, 1.0, target_size=(1920, 1080))

    assert len(submissions) == 1
    assert submissions[0].target_size == (1920, 1080)


def test_consumer_forwards_stream_target_size_to_native_sink(monkeypatch):
    """End to end through ``DirectSbsOutputConsumer`` with the real sink."""

    class NativeFrame:
        released = False

        def release(self):
            self.released = True

    shutdown = threading.Event()
    output = _bare_output()
    submissions = []

    def _should_submit(now):  # submit every frame
        shutdown.set()
        return True

    monkeypatch.setattr(output, "should_submit_frame", _should_submit)
    monkeypatch.setattr(output, "_ensure_worker", lambda: None)
    monkeypatch.setattr(output, "_enqueue", submissions.append)

    native = NativeFrame()
    consumer = DirectSbsOutputConsumer(
        runtime_q=queue.Queue(),
        shutdown_event=shutdown,
        output=output,
        source_stat_inc=lambda *_args, **_kwargs: None,
        target_size=(1920, 1080),
    )
    consumer.runtime_q.put(
        (
            SimpleNamespace(
                native_stream_frame=native,
                output_display_size=(3840, 2160),
                output_format="half_sbs",
            ),
            1.0,
        )
    )
    consumer.run()

    assert native.released is False
    assert len(submissions) == 1
    assert submissions[0].target_size == (1920, 1080)


def test_native_rtmp_muxer_command_copies_video_packets():
    output = _bare_output()
    output.ffmpeg_path = Path("ffmpeg")
    output.stream_key = "live"
    output.protocol = "RTMP"
    output.port = 1122
    output._audio_input_args = list
    output._audio_filter_graph = lambda **_: "anull"

    command = output._muxer_command(1920, 1080, "hevc")

    assert command[command.index("-f") + 1] == "mpegts"
    assert command[command.index("-c:v") + 1] == "copy"
    assert "-an" in command
    assert command[-1] == "rtsp://127.0.0.1:8554/live?pkt_size=1452"
    # ``nobuffer`` would drop the SPS/PPS-carrying first access unit.
    assert "nobuffer" not in command[command.index("-fflags") + 1]
    assert command[command.index("-probesize") + 1] == "32768"


def test_native_rtmp_timestamps_follow_the_clock_across_idle_frames(monkeypatch):
    from streaming import videotoolbox_output

    now = [50.0]
    monkeypatch.setattr(videotoolbox_output.time, "monotonic", lambda: now[0])
    output = _bare_output()
    output.fps = 30
    output._encoder = SimpleNamespace(encode_native_frame=lambda _frame, **_kwargs: {"data": b"x"})
    output._muxer = SimpleNamespace(stdin=SimpleNamespace(write=lambda _data: None, flush=lambda: None))
    sent = []
    output._timestamp_muxer = SimpleNamespace(wrap=lambda packet: sent.append(packet.pts) or b"")
    output._encoded_size = (1920, 1080)

    for offset in (0.0, 0.0, 25.0):
        now[0] = 50.0 + offset
        output._process_submission(
            _NativeSubmission(
                native_frame=SimpleNamespace(release=lambda: None),
                output_format="half_sbs",
                target_size=(1920, 1080),
                capture_timestamp_ns=1,
            )
        )

    assert sent == [0, 1, 750]


def test_native_sink_keeps_one_publisher_when_frame_kind_changes(monkeypatch):
    output = _bare_output()
    stopped, closed = [], []
    monkeypatch.setattr(output, "_stop_ffmpeg_publisher", lambda: stopped.append(True))
    monkeypatch.setattr(output, "_close_pipeline", lambda: closed.append(True))
    output.ffmpeg_process = None
    host = SimpleNamespace(native_stream_frame=None)
    native = SimpleNamespace(native_stream_frame=object())

    assert output.accepts_runtime_result(native)
    assert not output.accepts_runtime_result(host) and not closed
    output._muxer = object()
    assert not output.accepts_runtime_result(host) and closed == [True]
    output.ffmpeg_process = object()
    assert output.accepts_runtime_result(native)
    assert stopped == [True] and output.ffmpeg_process is None
