from __future__ import annotations

import collections
import ctypes
import os
import socket
import struct
import threading
import time
from pathlib import Path
from typing import Any


def _opus_library_candidates() -> list[str]:
    packaged = Path(__file__).resolve().with_name("native_rtsp_output") / "opus.dll"
    return [
        os.environ.get("D2S_OPUS_PATH", ""),
        str(packaged),
        "opus.dll",
    ]


def _pack_rtp_header(
    *, payload_type: int, marker: bool, sequence: int, timestamp: int, ssrc: int
) -> bytes:
    if not 0 <= payload_type <= 127:
        raise ValueError(f"RTP payload type must be 0..127, got {payload_type}")
    marker_payload = (0x80 if marker else 0) | payload_type
    return struct.pack(
        ">BBHII",
        0x80,
        marker_payload,
        sequence & 0xFFFF,
        timestamp & 0xFFFFFFFF,
        ssrc & 0xFFFFFFFF,
    )


def _ntp_timestamp(now: float | None = None) -> tuple[int, int]:
    """Return an RTCP NTP timestamp for the wall clock corresponding to media time."""
    wall_time = time.time() if now is None else float(now)
    seconds = int(wall_time) + 2_208_988_800
    fraction = int((wall_time - int(wall_time)) * (1 << 32)) & 0xFFFFFFFF
    return seconds & 0xFFFFFFFF, fraction


def _audio_pacing_step(deadline: float | None, now: float, sent_at: float | None = None) -> tuple[float, float]:
    """Return the wait before the next Opus packet and the due time of the one after it.

    Due times follow the sample clock, so a late wake is made up at no more than twice the packet rate.
    """
    packet_seconds = 960 / 48000
    if deadline is None:
        deadline = now
    send_at = deadline if sent_at is None else max(deadline, sent_at + packet_seconds / 2)
    return max(0.0, send_at - now), deadline + packet_seconds


class _Opus:
    OPUS_APPLICATION_AUDIO = 2049

    def __init__(self) -> None:
        candidates = _opus_library_candidates()
        error = None
        for candidate in candidates:
            if not candidate:
                continue
            try:
                self.lib = ctypes.CDLL(candidate)
                break
            except OSError as exc:
                error = exc
        else:
            raise RuntimeError(f"native Opus library unavailable: {error}")
        self.lib.opus_encoder_create.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)
        ]
        self.lib.opus_encoder_create.restype = ctypes.c_void_p
        self.lib.opus_encode.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int16), ctypes.c_int,
            ctypes.POINTER(ctypes.c_ubyte), ctypes.c_int
        ]
        self.lib.opus_encode.restype = ctypes.c_int
        self.lib.opus_encoder_destroy.argtypes = [ctypes.c_void_p]
        self.encoder = ctypes.c_void_p()
        result = ctypes.c_int()
        self.encoder = self.lib.opus_encoder_create(
            48000, 2, self.OPUS_APPLICATION_AUDIO, ctypes.byref(result)
        )
        if not self.encoder or result.value != 0:
            raise RuntimeError(f"opus_encoder_create failed: {result.value}")

    def encode(self, pcm: bytes) -> bytes:
        samples = len(pcm) // (2 * 2)
        if samples != 960:
            raise ValueError(f"Opus input must be 20 ms stereo PCM, got {samples} frames")
        source = (ctypes.c_int16 * (samples * 2)).from_buffer_copy(pcm)
        destination = (ctypes.c_ubyte * 4000)()
        size = self.lib.opus_encode(self.encoder, source, samples, destination, 4000)
        if size < 0:
            raise RuntimeError(f"opus_encode failed: {size}")
        return bytes(destination[:size])

    def close(self) -> None:
        if self.encoder:
            self.lib.opus_encoder_destroy(self.encoder)
            self.encoder = ctypes.c_void_p()


class NativeRtspAvOutput:
    """FFmpeg-free RTSP/RTP publisher for timestamped NativeNVENC packets."""

    synchronous_submit = True

    def __init__(
        self,
        encoder: Any,
        *,
        host: str,
        port: int,
        stream_key: str,
        fps: int,
        audio_sender: Any | None = None,
    ) -> None:
        self.encoder = encoder
        self.host = str(host)
        self.port = int(port)
        self.stream_key = str(stream_key).strip("/") or "live"
        self.fps = max(1, int(fps))
        self.audio_sender = audio_sender
        self._video_batch_bytes = max(
            4 * 1024,
            int(os.environ.get("D2S_NATIVE_RTP_BATCH_BYTES", str(16 * 1024))),
        )
        self._audio_prebuffer_frames = max(
            2 * 960,
            int(os.environ.get("D2S_NATIVE_AUDIO_PREBUFFER_FRAMES", str(6 * 960))),
        )
        self._socket: socket.socket | None = None
        self._socket_write_lock = threading.Lock()
        self._session = ""
        self._cseq = 0
        self._video_seq = 0
        self._audio_seq = 0
        self._video_ssrc = 0xD2500001
        self._audio_ssrc = 0xD2500002
        self._rtcp_cname = b"desktop2stereo-native"
        # Both RTP clocks are anchored to this one media clock.  RTCP Sender
        # Reports map these RTP timestamps to the same NTP timeline so the
        # browser can synchronize the two tracks instead of treating them as
        # independent streams.
        self._media_clock_started = time.monotonic()
        self._video_timestamp = 0
        self._audio_capture_origin: float | None = None
        self._audio_timestamp = 0
        self._last_audio_timestamp = 0
        self._audio_stop = threading.Event()
        self._audio_thread: threading.Thread | None = None
        self._audio_socket: socket.socket | None = None
        self._opus: _Opus | None = None
        self._audio_buffer = bytearray()
        self._network_bytes_sent = 0
        self._network_rate_started = time.monotonic()
        self._network_rate_bytes = 0
        self._network_rate_time = self._network_rate_started
        self._network_bitrate_mbps = 0.0
        # Keep the network writer bounded.  Video is disposable under
        # downstream backpressure; audio and RTCP must remain real-time.
        self._max_video_queue = max(
            2,
            int(os.environ.get("D2S_NATIVE_VIDEO_QUEUE_DEPTH", "3")),
        )
        self._audio_write_queue: collections.deque[bytes] = collections.deque()
        self._video_write_queue: collections.deque[tuple[float | None, list[bytes]]] = collections.deque()
        self._write_condition = threading.Condition()
        self._video_backpressure_events = 0
        self._writer_stop = threading.Event()
        self._writer_thread: threading.Thread | None = None
        self._video_rtp_packets = 0
        self._video_rtp_octets = 0
        self._audio_rtp_packets = 0
        self._audio_rtp_octets = 0
        self._last_video_rtcp_at = 0.0
        self._last_audio_rtcp_at = 0.0
        self._url = f"rtsp://{self.host}:{self.port}/{self.stream_key}"

    @property
    def current_network_bitrate_mbps(self) -> float:
        return float(self._network_bitrate_mbps)

    def start(self) -> None:
        self._socket = socket.create_connection((self.host, self.port), timeout=5.0)
        self._socket.settimeout(5.0)
        sdp = (
            "v=0\r\n"
            "o=- 0 0 IN IP4 127.0.0.1\r\n"
            "s=Desktop2Stereo NativeNVENC\r\n"
            "t=0 0\r\n"
            "a=control:*\r\n"
            "m=video 0 RTP/AVP/TCP 96\r\n"
            "a=rtpmap:96 H264/90000\r\n"
            "a=fmtp:96 packetization-mode=1\r\n"
            "a=control:trackID=0\r\n"
            "m=audio 0 RTP/AVP/TCP 111\r\n"
            "a=rtpmap:111 opus/48000/2\r\n"
            "a=fmtp:111 useinbandfec=1\r\n"
            "a=control:trackID=1\r\n"
        ).encode()
        self._request("ANNOUNCE", self._url, {"Content-Type": "application/sdp"}, sdp)
        response = self._request(
            "SETUP", self._url + "/trackID=0",
            {"Transport": "RTP/AVP/TCP;unicast;interleaved=0-1;mode=record"},
        )
        self._session = response["headers"].get("session", "").split(";", 1)[0]
        self._request(
            "SETUP", self._url + "/trackID=1",
            {
                "Transport": "RTP/AVP/TCP;unicast;interleaved=2-3;mode=record",
                "Session": self._session,
            },
        )
        self._request("RECORD", self._url, {"Session": self._session})
        self._start_media_writer()
        if self.audio_sender is not None:
            self._opus = _Opus()
            self._audio_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._audio_socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
            self._audio_socket.bind(("127.0.0.1", int(self.audio_sender.port)))
            self._audio_socket.settimeout(0.2)
            self._audio_thread = threading.Thread(
                target=self._audio_loop, name="NativeNvencOpus", daemon=True
            )
            self._audio_thread.start()
        print(
            "[DirectSbsStream] NativeNVENC RTSP/RTP active: "
            f"video=H264/90000 audio={'Opus/48000' if self._opus else 'none'} "
            f"video_batch={self._video_batch_bytes} audio_packet=960frames/20ms "
            f"audio_prebuffer={self._audio_prebuffer_frames * 1000 // 48000}ms "
            "audio_pacing=clocked-jitter-buffer ffmpeg=disabled",
            flush=True,
        )

    def _request(self, method: str, url: str, headers: dict[str, str], body: bytes = b""):
        if self._socket is None:
            raise RuntimeError("Native RTSP socket is not connected")
        self._cseq += 1
        lines = [f"{method} {url} RTSP/1.0", f"CSeq: {self._cseq}"]
        if body:
            lines.append(f"Content-Length: {len(body)}")
        lines.extend(f"{key}: {value}" for key, value in headers.items())
        self._socket.sendall(("\r\n".join(lines) + "\r\n\r\n").encode() + body)
        raw = bytearray()
        while b"\r\n\r\n" not in raw:
            chunk = self._socket.recv(4096)
            if not chunk:
                raise RuntimeError("MediaMTX closed native RTSP connection")
            raw.extend(chunk)
        header, _, remainder = bytes(raw).partition(b"\r\n\r\n")
        lines = header.decode("latin1").split("\r\n")
        status = int(lines[0].split()[1])
        response_headers = {}
        for line in lines[1:]:
            key, _, value = line.partition(":")
            response_headers[key.casefold()] = value.strip()
        length = int(response_headers.get("content-length", "0"))
        while len(remainder) < length:
            remainder += self._socket.recv(4096)
        if status >= 300:
            raise RuntimeError(f"RTSP {method} failed: {status} {lines[0]}")
        return {"headers": response_headers}

    @staticmethod
    def _annexb_nals(data: bytes):
        markers: list[tuple[int, int]] = []
        search_from = 0
        while True:
            three_byte_marker = data.find(b"\x00\x00\x01", search_from)
            if three_byte_marker < 0:
                break
            marker = three_byte_marker
            if marker > 0 and data[marker - 1] == 0:
                marker -= 1
            start = three_byte_marker + 3
            markers.append((marker, start))
            search_from = start
        if not markers:
            if data:
                yield data
            return
        for pos, (_marker, start) in enumerate(markers):
            end = markers[pos + 1][0] if pos + 1 < len(markers) else len(data)
            if end > start:
                yield data[start:end]

    def _start_media_writer(self) -> None:
        self._writer_thread = threading.Thread(
            target=self._media_writer_loop,
            name="NativeNvencRtpWriter",
            daemon=True,
        )
        self._writer_thread.start()

    def _media_writer_loop(self) -> None:
        while True:
            with self._write_condition:
                while not self._writer_stop.is_set() and not (
                    self._audio_write_queue or self._video_write_queue
                ):
                    self._write_condition.wait(timeout=0.1)
                if not self._audio_write_queue and not self._video_write_queue:
                    if self._writer_stop.is_set():
                        return
                    continue
                # Audio and RTCP are latency-sensitive.  They may jump ahead
                # of video, but video itself remains timestamp paced.
                if self._audio_write_queue:
                    payload = self._audio_write_queue.popleft()
                else:
                    due_at, payloads = self._video_write_queue[0]
                    now = time.monotonic()
                    if not self._writer_stop.is_set() and due_at is not None and due_at > now:
                        self._write_condition.wait(timeout=due_at - now)
                        continue
                    self._video_write_queue.popleft()
                    self._write_condition.notify_all()
                    payload = None
            if self._socket is None:
                continue
            if payload is not None:
                payloads = [payload]
            if payload is None:
                payloads, packet_count, octet_count = self._assign_video_sequences(payloads)
            else:
                packet_count = octet_count = 0
            for video_payload in payloads:
                with self._socket_write_lock:
                    self._socket.sendall(video_payload)
                self._video_rtp_packets += packet_count
                self._video_rtp_octets += octet_count
                packet_count = octet_count = 0
                now = time.monotonic()
                self._network_bytes_sent += len(video_payload)
                elapsed = now - self._network_rate_time
                if elapsed >= 0.5:
                    self._network_bitrate_mbps = (
                        (self._network_bytes_sent - self._network_rate_bytes)
                        * 8.0 / elapsed / 1_000_000.0
                    )
                    self._network_rate_bytes = self._network_bytes_sent
                    self._network_rate_time = now

    @staticmethod
    def _interleaved_frame(channel: int, packet: bytes) -> bytes:
        return b"$" + bytes([channel]) + struct.pack(">H", len(packet)) + packet

    def _interleaved(
        self,
        channel: int,
        packet: bytes,
        *,
        priority: int = 1,
        due_at: float | None = None,
    ) -> None:
        self._interleaved_batch(
            self._interleaved_frame(channel, packet),
            priority=priority,
            due_at=due_at,
        )

    def _interleaved_batch(
        self,
        frames: bytes | bytearray,
        *,
        priority: int = 1,
        due_at: float | None = None,
    ) -> None:
        if self._socket is None:
            raise RuntimeError("Native RTSP socket is closed")
        if not frames:
            return
        payload = bytes(frames)
        with self._write_condition:
            if int(priority) == 0:
                self._audio_write_queue.append(payload)
            else:
                self._video_write_queue.append((due_at, [payload]))
            self._write_condition.notify()

    def _assign_video_sequences(self, batches: list[bytes]) -> tuple[list[bytes], int, int]:
        """Assign RTP sequence numbers only to a frame that is actually sent."""
        assigned: list[bytes] = []
        packet_count = 0
        octet_count = 0
        for batch in batches:
            payload = bytearray(batch)
            cursor = 0
            while cursor < len(payload):
                if len(payload) - cursor < 4 or payload[cursor] != 0x24:
                    raise RuntimeError("invalid interleaved video batch")
                size = int.from_bytes(payload[cursor + 2:cursor + 4], "big")
                end = cursor + 4 + size
                if size < 12 or end > len(payload):
                    raise RuntimeError("invalid interleaved RTP video packet")
                struct.pack_into(">H", payload, cursor + 6, self._video_seq)
                self._video_seq = (self._video_seq + 1) & 0xFFFF
                packet_count += 1
                octet_count += size - 12
                cursor = end
            assigned.append(bytes(payload))
        return assigned, packet_count, octet_count

    def _enqueue_video_frame(self, batches: list[bytes], due_at: float) -> None:
        if not batches:
            return
        with self._write_condition:
            while len(self._video_write_queue) >= self._max_video_queue and not self._writer_stop.is_set():
                self._video_backpressure_events += 1
                if self._video_backpressure_events == 1 or self._video_backpressure_events % 30 == 0:
                    print(
                        "[DirectSbsStream] Native RTP video backpressure: "
                        f"count={self._video_backpressure_events} depth={self._max_video_queue}",
                        flush=True,
                    )
                self._write_condition.wait(timeout=0.1)
            if self._writer_stop.is_set():
                return
            self._video_write_queue.append((due_at, batches))
            self._write_condition.notify()

    def _send_rtcp_sender_report(self, kind: str, rtp_timestamp: int, *, force: bool = False) -> None:
        now = time.monotonic()
        if kind == "video":
            if not force and now - self._last_video_rtcp_at < 1.0:
                return
            self._last_video_rtcp_at = now
            ssrc = self._video_ssrc
            packet_count = self._video_rtp_packets
            octet_count = self._video_rtp_octets
            channel = 1
        else:
            if not force and now - self._last_audio_rtcp_at < 1.0:
                return
            self._last_audio_rtcp_at = now
            ssrc = self._audio_ssrc
            packet_count = self._audio_rtp_packets
            octet_count = self._audio_rtp_octets
            channel = 3
        ntp_seconds, ntp_fraction = _ntp_timestamp()
        # RFC 3550 RTCP SR: V/P/RC, PT=200, length=6, then one sender block.
        sender_report = struct.pack(
            ">BBHIIIIII",
            0x80, 200, 6, ssrc,
            ntp_seconds, ntp_fraction, int(rtp_timestamp) & 0xFFFFFFFF,
            packet_count & 0xFFFFFFFF, octet_count & 0xFFFFFFFF,
        )
        # RFC 3550 requires an RTCP compound packet to carry an SDES CNAME.
        # The same CNAME on both SSRCs tells the receiver that audio and video
        # belong to one synchronization context.
        cname = self._rtcp_cname[:255]
        sdes_body = bytes([1, len(cname)]) + cname + b"\x00"
        sdes_body += b"\x00" * ((4 - ((4 + len(sdes_body)) % 4)) % 4)
        # RTCP length counts the complete packet after the 4-byte header;
        # include the 4-byte SSRC before the SDES item body.
        sdes_length = (8 + len(sdes_body)) // 4 - 1
        sdes = struct.pack(">BBH", 0x81, 202, sdes_length) + struct.pack(">I", ssrc) + sdes_body
        self._interleaved(channel, sender_report + sdes, priority=0)

    def _send_h264(self, data: bytes, timestamp: int) -> None:
        batch = bytearray()
        frame_batches: list[bytes] = []
        due_at = self._media_clock_started + (timestamp / 90000.0)
        nals = list(self._annexb_nals(data))
        for nal_index, nal in enumerate(nals):
            if not nal:
                continue
            marker = nal_index == len(nals) - 1
            if len(nal) <= 1400:
                payload = nal
                packet = _pack_rtp_header(
                    payload_type=96,
                    marker=marker,
                    sequence=0,
                    timestamp=timestamp,
                    ssrc=self._video_ssrc,
                ) + payload
                batch.extend(self._interleaved_frame(0, packet))
                if len(batch) >= self._video_batch_bytes:
                    frame_batches.append(bytes(batch))
                    batch.clear()
                continue
            first = True
            offset = 1
            while offset < len(nal):
                piece = nal[offset:offset + 1399]
                offset += len(piece)
                last = offset >= len(nal)
                fu_header = (0x80 if first else 0) | (0x40 if last else 0) | (nal[0] & 0x1F)
                payload = bytes([(nal[0] & 0xE0) | 28, fu_header]) + piece
                packet = _pack_rtp_header(
                    payload_type=96,
                    marker=marker and last,
                    sequence=0,
                    timestamp=timestamp,
                    ssrc=self._video_ssrc,
                ) + payload
                batch.extend(self._interleaved_frame(0, packet))
                if len(batch) >= self._video_batch_bytes:
                    frame_batches.append(bytes(batch))
                    batch.clear()
                first = False
        if batch:
            frame_batches.append(bytes(batch))
        self._enqueue_video_frame(frame_batches, due_at)
        self._send_rtcp_sender_report("video", self._video_timestamp)

    def _audio_loop(self) -> None:
        assert self._audio_socket is not None and self._opus is not None
        frame_size = 960 * 2 * 2
        prebuffer_size = self._audio_prebuffer_frames * 2 * 2
        packet_seconds = 960 / 48000
        next_send_at: float | None = None
        sent_at: float | None = None
        underruns = 0

        while not self._audio_stop.is_set():
            if next_send_at is None:
                self._audio_socket.settimeout(0.2)
                try:
                    self._audio_buffer.extend(self._audio_socket.recv(65536))
                except socket.timeout:
                    continue
                if self._audio_capture_origin is None:
                    self._audio_capture_origin = time.monotonic()
                    self._audio_timestamp = max(
                        0,
                        int((self._audio_capture_origin - self._media_clock_started) * 48000),
                    )
                if len(self._audio_buffer) < prebuffer_size:
                    continue
                # WASAPI returns 4096-frame blocks about every 85 ms. Starting
                # only after six Opus packets are buffered prevents those block
                # boundaries from becoming alternating 25/15 ms RTP intervals.
                next_send_at = time.perf_counter()
                self._audio_socket.settimeout(0.0)

            # Pace with perf_counter and sleep: on Windows a socket timeout
            # and monotonic() both round up to 15.6 ms timer ticks.
            now = time.perf_counter()
            delay, following_send_at = _audio_pacing_step(next_send_at, now, sent_at)
            if delay > 0.0:
                time.sleep(min(delay, packet_seconds))
                continue
            try:
                while True:
                    self._audio_buffer.extend(self._audio_socket.recv(65536))
            except BlockingIOError:
                pass

            if len(self._audio_buffer) >= frame_size:
                pcm = bytes(self._audio_buffer[:frame_size])
                del self._audio_buffer[:frame_size]
            else:
                # Keep RTP continuous during a rare capture underrun. Preserve
                # temporal order by padding the available PCM with silence.
                pcm = bytes(self._audio_buffer)
                self._audio_buffer.clear()
                pcm += bytes(frame_size - len(pcm))
                underruns += 1
                if underruns == 1 or underruns % 50 == 0:
                    print(
                        "[DirectSbsStream] Native Opus jitter buffer underrun: "
                        f"count={underruns} buffered={len(self._audio_buffer) // 4}frames",
                        flush=True,
                    )

            encoded = self._opus.encode(pcm)
            header = _pack_rtp_header(
                payload_type=111,
                marker=False,
                sequence=self._audio_seq,
                timestamp=self._audio_timestamp,
                ssrc=self._audio_ssrc,
            )
            self._audio_seq = (self._audio_seq + 1) & 0xFFFF
            self._last_audio_timestamp = self._audio_timestamp
            self._audio_timestamp += 960
            self._audio_rtp_packets += 1
            self._audio_rtp_octets += len(encoded)
            self._interleaved(2, header + encoded, priority=0)
            self._send_rtcp_sender_report("audio", self._last_audio_timestamp)
            next_send_at = following_send_at
            sent_at = now

    def submit_cuda_frame(self, frame: Any) -> None:
        for packet in self.encoder.encode_timed(frame):
            if packet.data:
                # Frames arrive at the source's pace, so stamp them on the audio's
                # clock. Counting frames falls behind whenever the screen is idle.
                self._video_timestamp = max(
                    self._video_timestamp + 1,
                    int((time.monotonic() - self._media_clock_started) * 90000),
                )
                self._send_h264(packet.data, self._video_timestamp)

    def close(self) -> None:
        self._audio_stop.set()
        if self._audio_thread is not None:
            self._audio_thread.join(timeout=1.0)
        if self._writer_thread is not None:
            with self._write_condition:
                self._writer_stop.set()
                self._write_condition.notify_all()
            self._writer_thread.join(timeout=2.0)
            self._writer_thread = None
        if self._audio_socket is not None:
            self._audio_socket.close()
        if self._opus is not None:
            self._opus.close()
        if self._socket is not None:
            try:
                if self._session:
                    self._request("TEARDOWN", self._url, {"Session": self._session})
            except Exception:
                pass
            self._socket.close()
            self._socket = None
        close = getattr(self.encoder, "close", None)
        if callable(close):
            close()
