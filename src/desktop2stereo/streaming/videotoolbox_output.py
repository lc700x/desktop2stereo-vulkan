"""Zero-readback macOS advanced streaming through native VideoToolbox."""

from __future__ import annotations

import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from streaming.direct_sbs import FfmpegDirectSbsOutput
from streaming.nvidia_encoder import H264MpegTsTimestampMuxer
from streaming.videotoolbox_encoder import VideoToolboxEncoder


@dataclass
class _NativeSubmission:
    native_frame: Any
    output_format: str
    target_size: tuple[int, int]
    capture_timestamp_ns: int
    force_keyframe: bool = False


class VideoToolboxDirectSbsOutput(FfmpegDirectSbsOutput):
    """Publish native Metal SBS frames without a host pixel-buffer round trip."""

    synchronous_submit = True

    def __init__(self, *, target_size: tuple[int, int] | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if self.os_name != "Darwin":
            raise RuntimeError("VideoToolbox streaming is available only on macOS")
        # The transport canvas (``stream_target_size``) is normally supplied per
        # frame by ``DirectSbsOutputConsumer``; keep the constructor value as a
        # fallback so the encoded size always matches what the rest of the
        # pipeline negotiates instead of the native capture resolution.
        self._default_target_size: tuple[int, int] | None = (
            (int(target_size[0]), int(target_size[1]))
            if isinstance(target_size, (tuple, list)) and len(target_size) == 2
            else None
        )
        self._submission_queue: queue.Queue[_NativeSubmission] = queue.Queue(maxsize=1)
        self._worker_stop = threading.Event()
        self._worker: threading.Thread | None = None
        self._worker_lock = threading.Lock()
        self._resource_lock = threading.Lock()
        self._encoder: VideoToolboxEncoder | None = None
        self._muxer: subprocess.Popen | None = None
        self._timestamp_muxer: H264MpegTsTimestampMuxer | None = None
        self._encoded_size: tuple[int, int] | None = None
        self._encoded_frame_index = 0
        self._video_started: float | None = None
        self._video_pts = -1
        self._force_keyframe = True
        self._metrics_started = time.monotonic()
        self._metrics_encoded = 0
        self._metrics_sent = 0
        self._metrics_dropped = 0
        self._metrics_encode_ms = 0.0
        self._metrics_send_ms = 0.0

    def submit_runtime_result(
        self,
        runtime_result: Any,
        capture_timestamp: float,
        *,
        target_size: tuple[int, int] | None = None,
    ) -> None:
        native_frame = getattr(runtime_result, "native_stream_frame", None)
        if native_frame is None:
            raise RuntimeError(
                "macOS RTMP requires the native CoreML/Metal stream path; "
                "enable CoreML and grant Screen Recording permission"
            )
        # Precedence: per-frame transport canvas from the consumer (kept in
        # sync with the FFmpeg path), then the constructor fallback, then the
        # native packed capture size. The encoder scales the native frame into
        # this canvas, so it must be the negotiated transport size rather than
        # the full capture resolution.
        size = target_size
        if not isinstance(size, (tuple, list)) or len(size) != 2:
            size = self._default_target_size
        if not isinstance(size, (tuple, list)) or len(size) != 2:
            size = getattr(runtime_result, "output_display_size", None)
        if not isinstance(size, (tuple, list)) or len(size) != 2:
            native_frame.release()
            raise RuntimeError("native RTMP frame has no output size")
        target_size = (int(size[0]), int(size[1]))
        if target_size[0] < 2 or target_size[1] < 2 or any(value & 1 for value in target_size):
            native_frame.release()
            raise RuntimeError(f"invalid native RTMP output size: {target_size}")
        submission = _NativeSubmission(
            native_frame=native_frame,
            output_format=str(getattr(runtime_result, "output_format", "half_sbs") or "half_sbs"),
            target_size=target_size,
            capture_timestamp_ns=max(0, int(float(capture_timestamp) * 1_000_000_000)),
        )
        try:
            object.__setattr__(runtime_result, "native_stream_frame", None)
        except (AttributeError, TypeError):
            pass
        self._ensure_worker()
        self._enqueue(submission)

    def _enqueue(self, submission: _NativeSubmission) -> None:
        while not self._worker_stop.is_set():
            try:
                self._submission_queue.put_nowait(submission)
                return
            except queue.Full:
                try:
                    stale = self._submission_queue.get_nowait()
                except queue.Empty:
                    continue
                try:
                    if stale.force_keyframe:
                        submission.force_keyframe = True
                    self._metrics_dropped += 1
                    stale.native_frame.release()
                finally:
                    self._submission_queue.task_done()
        submission.native_frame.release()

    def _ensure_worker(self) -> None:
        with self._worker_lock:
            if self._worker_stop.is_set():
                return
            if self._worker is not None and self._worker.is_alive():
                return
            self._worker = threading.Thread(
                target=self._run_worker,
                name="D2SVideoToolboxRtmp",
                daemon=True,
            )
            self._worker.start()

    def _muxer_command(self, width: int, height: int, codec: str) -> list[str]:
        audio_args = self._audio_input_args()
        command = [
            str(self.ffmpeg_path),
            "-hide_banner",
            "-loglevel",
            "warning",
            # Do NOT use ``nobuffer``: it discards the initial access unit
            # during probing, and that packet carries the SPS/PPS (VPS/SPS/PPS
            # for HEVC) without which the muxed stream is undecodable (same
            # failure the AMD AMF muxer already guards against).
            "-fflags",
            "+genpts",
            "-flags",
            "low_delay",
            # The MPEG-TS demuxer must buffer enough to read PAT/PMT plus the
            # first access unit's SPS/PPS over a non-seekable pipe; too small a
            # probesize fails with "could not find codec parameters".
            "-probesize",
            "32768",
            "-analyzeduration",
            "0",
            # An idle screen leaves gaps in the timestamps. FFmpeg would treat one
            # over 10 s as a discontinuity and close it, shifting video off the audio.
            "-dts_delta_threshold",
            "86400",
            "-f",
            "mpegts",
            "-i",
            "pipe:0",
        ]
        if audio_args:
            command.extend(["-thread_queue_size", "512", *audio_args])
        command.extend(["-map", "0:v:0"])
        if audio_args:
            command.extend(["-map", "1:a:0", "-af", self._audio_filter_graph()])
        command.extend(["-c:v", "copy", "-an" if not audio_args else "-c:a"])
        if audio_args:
            # RTMP transport requires AAC; Opus is only valid on the WebRTC
            # path (matches the shared native muxer).
            if self.protocol == "WEBRTC":
                command.extend(
                    ["libopus", "-ar", "48000", "-ac", "2", "-b:a", "96k"]
                )
            else:
                command.extend(["aac", "-ar", "48000", "-b:a", "128k"])
        command.extend(
            [
                "-muxdelay",
                "0",
                "-muxpreload",
                "0",
                "-flush_packets",
                "1",
                "-max_interleave_delta",
                "100000",
                "-f",
                "rtsp",
                "-rtsp_transport",
                "tcp",
                "-pkt_size",
                "1452",
                f"rtsp://127.0.0.1:{self.publish_rtsp_port}/{self.stream_key}?pkt_size=1452",
            ]
        )
        return command

    def _start_pipeline(self, width: int, height: int) -> None:
        codec = "hevc" if self.use_hevc else "h264"
        budget = self._dynamic_stream_rate_budget(width, height)
        bitrate_mbps = budget[0] if budget is not None else 10
        encoder = VideoToolboxEncoder(
            width,
            height,
            self.fps,
            bitrate_mbps * 1_000_000,
            hevc=self.use_hevc,
            fit_mode=self.fit_mode,
            display_mode=self.display_mode,
            input_size=self.input_size,
        )
        process = subprocess.Popen(
            self._muxer_command(width, height, codec),
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        time.sleep(0.05)
        if process.poll() is not None:
            detail = b""
            if process.stderr is not None:
                detail = process.stderr.read(2048)
            encoder.close()
            raise RuntimeError(
                "VideoToolbox RTMP muxer exited during startup: "
                + detail.decode("utf-8", errors="replace")[-512:]
            )
        with self._resource_lock:
            self._encoder = encoder
            self._muxer = process
            self._encoded_size = (width, height)
            self._timestamp_muxer = H264MpegTsTimestampMuxer(
                fps=max(1, int(self.fps)), codec=codec
            )
            self._encoded_frame_index = 0
            self._video_started = None
            self._video_pts = -1
            self._force_keyframe = True
        print(
            f"[DirectSbsStream] native VideoToolbox RTMP active: "
            f"{width}x{height}@{self.fps} codec={codec} "
            f"bitrate={bitrate_mbps}M zero_readback=True",
            flush=True,
        )

    def _close_pipeline(self) -> None:
        with self._resource_lock:
            encoder = self._encoder
            process = self._muxer
            self._encoder = None
            self._muxer = None
            self._timestamp_muxer = None
            self._encoded_size = None
        if process is not None:
            try:
                if process.stdin is not None:
                    process.stdin.close()
            except OSError:
                pass
            self._stop_process(process)
        if encoder is not None:
            encoder.close()

    def _process_submission(self, submission: _NativeSubmission) -> None:
        encode_started = time.perf_counter()
        try:
            with self._resource_lock:
                size = self._encoded_size
                muxer = self._timestamp_muxer
                process = self._muxer
                encoder = self._encoder
                frame_index = self._encoded_frame_index
                force_keyframe = self._force_keyframe
            if size != submission.target_size or muxer is None:
                self._close_pipeline()
                self._start_pipeline(*submission.target_size)
                with self._resource_lock:
                    muxer = self._timestamp_muxer
                    process = self._muxer
                    encoder = self._encoder
                    frame_index = self._encoded_frame_index
                    force_keyframe = self._force_keyframe
            assert muxer is not None and process is not None and encoder is not None
            access_unit = encoder.encode_native_frame(
                submission.native_frame,
                output_format=submission.output_format,
                frame_index=frame_index,
                force_keyframe=force_keyframe,
            )
            encode_ms = (time.perf_counter() - encode_started) * 1000.0
            # Timestamps (in 1/fps ticks) follow the clock, not the frame count:
            # an idle screen sends fewer frames than the stream rate.
            now = time.monotonic()
            if self._video_started is None:
                self._video_started = now
            self._video_pts = max(self._video_pts + 1, round((now - self._video_started) * self.fps))
            packet = SimpleNamespace(
                data=bytes(access_unit["data"]),
                pts=self._video_pts,
                dts=self._video_pts,
                duration=1,
            )
            transport = muxer.wrap(packet)
            send_started = time.perf_counter()
            if process.stdin is None:
                raise RuntimeError("VideoToolbox RTMP stdin is unavailable")
            process.stdin.write(transport)
            process.stdin.flush()
            send_ms = (time.perf_counter() - send_started) * 1000.0
            with self._resource_lock:
                self._encoded_frame_index += 1
                self._force_keyframe = False
            self._metrics_encoded += 1
            self._metrics_sent += 1
            self._metrics_encode_ms += encode_ms
            self._metrics_send_ms += send_ms
        finally:
            submission.native_frame.release()

    def _run_worker(self) -> None:
        while not self._worker_stop.is_set():
            try:
                submission = self._submission_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self._process_submission(submission)
            except Exception as exc:  # noqa: BLE001 - keep sink alive for the next frame
                self._metrics_dropped += 1
                print(
                    f"[DirectSbsStream] VideoToolbox RTMP frame failed: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
                self._close_pipeline()
            finally:
                self._submission_queue.task_done()
                self._report_metrics()

    def _report_metrics(self) -> None:
        now = time.monotonic()
        elapsed = now - self._metrics_started
        if elapsed < 5.0:
            return
        encoded = self._metrics_encoded
        sent = self._metrics_sent
        dropped = self._metrics_dropped
        encode_total = self._metrics_encode_ms
        send_total = self._metrics_send_ms
        self._metrics_started = now
        self._metrics_encoded = 0
        self._metrics_sent = 0
        self._metrics_dropped = 0
        self._metrics_encode_ms = 0.0
        self._metrics_send_ms = 0.0
        print(
            "[DirectSbsStream] VideoToolbox RTMP: "
            f"encoded={encoded / elapsed:.1f} fps, sent={sent / elapsed:.1f} fps, "
            f"dropped={dropped}, encode={encode_total / max(1, encoded):.1f} ms, "
            f"send={send_total / max(1, sent):.1f} ms",
            flush=True,
        )

    def close(self) -> None:
        self._worker_stop.set()
        while True:
            try:
                submission = self._submission_queue.get_nowait()
            except queue.Empty:
                break
            try:
                submission.native_frame.release()
            finally:
                self._submission_queue.task_done()
        worker = self._worker
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=3.0)
        self._worker = None
        self._close_pipeline()
        super().close()


def create_macos_video_toolbox_output(**kwargs: Any) -> VideoToolboxDirectSbsOutput:
    if sys.platform != "darwin":
        raise RuntimeError("VideoToolboxDirectSbsOutput is macOS-only")
    return VideoToolboxDirectSbsOutput(**kwargs)


__all__ = ["VideoToolboxDirectSbsOutput", "create_macos_video_toolbox_output"]
