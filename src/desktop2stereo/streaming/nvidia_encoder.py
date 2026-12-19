from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
import subprocess
import threading
from typing import Any


@lru_cache(maxsize=1)
def _nv12_kernel():
    """Compile the existing BT.601 conversion as one CUDA pass when Triton exists."""
    import triton
    import triton.language as tl

    @triton.jit
    def color(src, x, y, sy: tl.constexpr, sx: tl.constexpr, sc: tl.constexpr,
              FLOAT: tl.constexpr, mask):
        offset = y * sy + x * sx
        r = tl.load(src + offset, mask=mask, other=0).to(tl.float32)
        g = tl.load(src + offset + sc, mask=mask, other=0).to(tl.float32)
        b = tl.load(src + offset + 2 * sc, mask=mask, other=0).to(tl.float32)
        if FLOAT:
            r = tl.minimum(1.0, tl.maximum(0.0, r)) * 255.0
            g = tl.minimum(1.0, tl.maximum(0.0, g)) * 255.0
            b = tl.minimum(1.0, tl.maximum(0.0, b)) * 255.0
        yy = tl.minimum(255.0, tl.maximum(0.0, 0.257 * r + 0.504 * g + 0.098 * b + 16.0))
        u = tl.minimum(255.0, tl.maximum(0.0, -0.148 * r - 0.291 * g + 0.439 * b + 128.0))
        v = tl.minimum(255.0, tl.maximum(0.0, 0.439 * r - 0.368 * g - 0.071 * b + 128.0))
        return yy, u, v

    @triton.jit
    def kernel(src, dst, width: tl.constexpr, height: tl.constexpr,
               sy: tl.constexpr, sx: tl.constexpr, sc: tl.constexpr,
               FLOAT: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        active = i < (width // 2) * (height // 2)
        x = (i % (width // 2)) * 2
        y = (i // (width // 2)) * 2
        y00, u00, v00 = color(src, x, y, sy, sx, sc, FLOAT, active)
        y01, u01, v01 = color(src, x + 1, y, sy, sx, sc, FLOAT, active)
        y10, u10, v10 = color(src, x, y + 1, sy, sx, sc, FLOAT, active)
        y11, u11, v11 = color(src, x + 1, y + 1, sy, sx, sc, FLOAT, active)
        base = y * width + x
        tl.store(dst + base, y00.to(tl.uint8), mask=active)
        tl.store(dst + base + 1, y01.to(tl.uint8), mask=active)
        tl.store(dst + base + width, y10.to(tl.uint8), mask=active)
        tl.store(dst + base + width + 1, y11.to(tl.uint8), mask=active)
        chroma = height * width + (y // 2) * width + x
        tl.store(dst + chroma, (((u00 + u10) + (u01 + u11)) * 0.25).to(tl.uint8), mask=active)
        tl.store(dst + chroma + 1, (((v00 + v10) + (v01 + v11)) * 0.25).to(tl.uint8), mask=active)

    return kernel


def rgb_cuda_to_nv12(frame: Any, *, encoder_stream: int = 0, destination: Any = None) -> tuple[Any, Any]:
    """Convert a CUDA RGB tensor to NV12 planes without downloading to CPU."""
    import torch

    image = frame.detach()
    if not bool(getattr(image, "is_cuda", False)):
        raise ValueError("PyNvVideoCodec GPU input requires a CUDA tensor")
    if image.ndim == 4:
        if int(image.shape[0]) != 1:
            raise ValueError(f"expected one frame, got {tuple(image.shape)!r}")
        image = image[0]
    if image.ndim != 3:
        raise ValueError(f"expected RGB HWC or CHW tensor, got {tuple(image.shape)!r}")
    if int(image.shape[0]) in (1, 3, 4):
        image = image[:3].permute(1, 2, 0)
    elif int(image.shape[-1]) in (1, 3, 4):
        image = image[..., :3]
    else:
        raise ValueError(f"unsupported RGB tensor shape: {tuple(image.shape)!r}")
    height, width = (int(image.shape[0]), int(image.shape[1]))
    if height % 2 or width % 2:
        raise ValueError("NV12 requires even width and height")
    if destination is not None and (
        destination.device != image.device or destination.dtype != torch.uint8
        or tuple(destination.shape) != (height * 3 // 2, width, 1) or not destination.is_contiguous()
    ):
        raise ValueError("NV12 destination must be contiguous uint8 on the input device with matching dimensions")
    producer_stream = torch.cuda.current_stream(device=image.device)
    # An explicitly shared stream already orders conversion before NVENC's
    # device copy. Unknown/default or different encoder streams still need
    # the legacy host hand-off wait to prevent reading unfinished planes.
    needs_handoff_wait = not encoder_stream or producer_stream.cuda_stream != encoder_stream
    # Keep the exact coefficients, rounding and 2x2 chroma footprint. The
    # single pass avoids full-resolution float planes and many kernel launches.
    if image.dtype in {torch.uint8, torch.float32} and image.shape[-1] == 3:
        try:
            from stereo_runtime.triton_runtime import triton_runtime_available

            if triton_runtime_available(image.device):
                nv12 = destination if destination is not None else torch.empty(
                    (height * 3 // 2, width, 1), dtype=torch.uint8, device=image.device,
                )
                import triton

                try:
                    kernel = _nv12_kernel()
                    kernel[(((height // 2) * (width // 2) + 255) // 256,)](
                        image, nv12, width, height, *image.stride(),
                        image.dtype == torch.float32, BLOCK=256, enable_fp_fusion=False,
                    )
                except triton.TritonError:
                    pass
                else:
                    if needs_handoff_wait:
                        producer_stream.synchronize()
                    return nv12[:height], nv12[height:].reshape(height // 2, width // 2, 2)
        except (ImportError, RuntimeError):
            # Retain the proven conversion on installations without Triton.
            pass
    if image.dtype == torch.uint8:
        rgb = image.float()
    else:
        # Runtime floating-point SBS output is normalized to 0..1.
        rgb = image.float().clamp(0.0, 1.0) * 255.0
    r, g, b = rgb.unbind(dim=-1)
    y = (0.257 * r + 0.504 * g + 0.098 * b + 16.0).clamp(0, 255).to(torch.uint8)
    u = (-0.148 * r - 0.291 * g + 0.439 * b + 128.0).clamp(0, 255)
    v = (0.439 * r - 0.368 * g - 0.071 * b + 128.0).clamp(0, 255)
    u = u.reshape(height // 2, 2, width // 2, 2).mean(dim=(1, 3))
    v = v.reshape(height // 2, 2, width // 2, 2).mean(dim=(1, 3))
    uv = torch.stack((u, v), dim=-1).reshape(height // 2, width).to(torch.uint8)
    nv12 = destination if destination is not None else torch.empty(
        (height * 3 // 2, width, 1), dtype=torch.uint8, device=image.device,
    )
    y_plane = nv12[:height]
    uv_plane = nv12[height:].reshape(height // 2, width // 2, 2)
    y_plane.copy_(y.unsqueeze(-1))
    uv_plane.copy_(uv.reshape(height // 2, width // 2, 2))
    if needs_handoff_wait:
        producer_stream.synchronize()
    return y_plane, uv_plane


@dataclass
class Nv12CudaFrame:
    """CUDA Array Interface adapter expected by PyNvVideoCodec GPU input."""

    y: Any
    uv: Any

    def cuda(self) -> list[Any]:
        return [self.y, self.uv]


class PyNvVideoCodecEncoder:
    """Small encoder adapter; muxing and transport remain outside this class."""

    def __init__(
        self,
        nvc: Any,
        width: int,
        height: int,
        *,
        hevc: bool,
        fps: int,
        bitrate: int,
        gpu_id: int = 0,
        cuda_stream: int = 0,
    ):
        self._nvc = nvc
        self._cuda_stream = int(cuda_stream)
        codec = "hevc" if hevc else "h264"
        frame_rate = max(1, int(fps))
        target_bitrate = max(1, int(bitrate))
        self._encoder = nvc.CreateEncoder(
            int(width),
            int(height),
            "NV12",
            False,
            codec=codec,
            fps=frame_rate,
            bitrate=target_bitrate,
            maxbitrate=max(target_bitrate, int(target_bitrate * 1.2)),
            gpu_id=max(0, int(gpu_id)),
            cudastream=int(cuda_stream),
            tuning_info="ultra_low_latency",
            preset="P1",
            rc="cbr",
            gop=frame_rate,
            idrperiod=frame_rate,
            # WebRTC low-latency streams must remain IPPP. B-frames require
            # display reordering and can make a slow browser reader lose the
            # reference chain when MediaMTX has to discard queued packets.
            bf=0,
            repeatspspps=1,
        )
        self._pending_nv12_frames: dict[int, tuple[Any, Any]] = {}

    def encode(self, rgb_cuda: Any) -> bytes:
        y, uv = rgb_cuda_to_nv12(rgb_cuda, encoder_stream=self._cuda_stream)
        packet = self._encoder.Encode(Nv12CudaFrame(y, uv))
        return self._packet_bytes(packet)

    def encode_access_units(
        self,
        rgb_cuda: Any,
        *,
        frame_index: int,
        force_idr: bool = False,
    ) -> list[dict[str, Any]]:
        """Encode a CUDA frame and preserve packet timestamps for GameStream."""
        y, uv = rgb_cuda_to_nv12(rgb_cuda, encoder_stream=self._cuda_stream)
        frame_index = max(0, int(frame_index))
        # NVENC can return an access unit several Encode() calls after the
        # corresponding input was submitted. Keep its CUDA planes alive until
        # that output timestamp proves the encoder has consumed them.
        self._pending_nv12_frames[frame_index] = (y, uv)
        params = self._nvc.NV_ENC_PIC_PARAMS()
        params.inputTimeStamp = frame_index
        params.frameIdx = frame_index
        params.encodePicFlags = (
            self._nvc.NV_ENC_PIC_FLAGS.FORCEIDR if force_idr else 0
        )
        packets = self._encoder.Encode(Nv12CudaFrame(y, uv), params)
        access_units = []
        for packet in packets or ():
            if isinstance(packet, dict):
                payload = bytes(packet.get("data", b""))
                timestamp = int(packet.get("timestamp", frame_index))
                picture_type = int(packet.get("picture_type", -1))
            else:
                payload = bytes(packet)
                timestamp = int(frame_index)
                picture_type = -1
            if payload:
                for pending_index in tuple(self._pending_nv12_frames):
                    if pending_index <= timestamp:
                        self._pending_nv12_frames.pop(pending_index, None)
                access_units.append(
                    {
                        "data": payload,
                        "frame_index": timestamp,
                        "idr": picture_type == 3,
                    }
                )
        return access_units

    def flush_access_units(self) -> list[dict[str, Any]]:
        """Return delayed encoder packets at the end of a Moonlight session."""
        packets = self._encoder.EndEncode()
        self._pending_nv12_frames.clear()
        access_units = []
        for packet in packets or ():
            if isinstance(packet, dict):
                payload = bytes(packet.get("data", b""))
                timestamp = int(packet.get("timestamp", 0))
                picture_type = int(packet.get("picture_type", -1))
            else:
                payload = bytes(packet)
                timestamp = 0
                picture_type = -1
            if payload:
                access_units.append(
                    {
                        "data": payload,
                        "frame_index": timestamp,
                        "idr": picture_type == 3,
                    }
                )
        return access_units

    def flush(self) -> bytes:
        return self._packet_bytes(self._encoder.EndEncode())

    @staticmethod
    def _packet_bytes(packets: Any) -> bytes:
        if packets is None:
            return b""
        if isinstance(packets, (bytes, bytearray, memoryview)):
            return bytes(packets)
        output = bytearray()
        for packet in packets:
            if isinstance(packet, dict):
                packet = packet.get("data", b"")
            output.extend(bytes(packet))
        return bytes(output)


class H264MpegTsTimestampMuxer:
    """Wrap timestamped H.264 or HEVC access units in MPEG-TS."""

    VIDEO_PID = 0x101
    PMT_PID = 0x100
    PROGRAM = 1

    def __init__(self, *, fps: int, codec: str = "h264") -> None:
        self.fps = max(1, int(fps))
        self._codec = "hevc" if str(codec).strip().casefold() in {"hevc", "h265"} else "h264"
        self._continuity = {0: 0, self.PMT_PID: 0, self.VIDEO_PID: 0}
        self._started = False

    @staticmethod
    def _crc32(data: bytes) -> int:
        crc = 0xFFFFFFFF
        for byte in data:
            crc ^= byte << 24
            for _ in range(8):
                crc = ((crc << 1) ^ 0x04C11DB7) & 0xFFFFFFFF if crc & 0x80000000 else (crc << 1) & 0xFFFFFFFF
        return crc

    @staticmethod
    def _pts_bytes(prefix: int, value: int) -> bytes:
        value = max(0, int(value)) & ((1 << 33) - 1)
        return bytes([
            prefix | ((value >> 30) & 0x07) << 1 | 1,
            (value >> 22) & 0xFF,
            ((value >> 15) & 0x7F) << 1 | 1,
            (value >> 7) & 0xFF,
            (value & 0x7F) << 1 | 1,
        ])

    def _section_packet(self, pid: int, section: bytes) -> bytes:
        packet = self._ts_header(pid, payload_start=True)
        payload = bytes([0]) + section
        return packet + payload + bytes(188 - len(packet) - len(payload))

    def _ts_header(self, pid: int, *, payload_start: bool, adaptation: bytes | None = None) -> bytes:
        cc = self._continuity[pid]
        self._continuity[pid] = (cc + 1) & 0x0F
        if adaptation is None:
            control = 1
        else:
            control = 3
        return bytes([
            0x47,
            (0x40 if payload_start else 0) | ((pid >> 8) & 0x1F),
            pid & 0xFF,
            (control << 4) | cc,
        ])

    def _pat(self) -> bytes:
        body = bytes([0x00, 0x01, 0xC1, 0x00, 0x00, 0xE0 | (self.PMT_PID >> 8), self.PMT_PID & 0xFF])
        section = bytes([0x00, 0xB0, len(body) + 4]) + body
        return self._section_packet(0, section + self._crc32(section).to_bytes(4, "big"))

    def _pmt(self) -> bytes:
        stream_type = 0x24 if self._codec == "hevc" else 0x1B
        body = bytes([
            0x00, 0x01, 0xC1, 0x00, 0x00,
            0xE0 | (self.VIDEO_PID >> 8), self.VIDEO_PID & 0xFF,
            0xF0, 0x00,
            stream_type, 0xE0 | (self.VIDEO_PID >> 8), self.VIDEO_PID & 0xFF, 0xF0, 0x00,
        ])
        section = bytes([0x02, 0xB0, len(body) + 4]) + body
        return self._section_packet(self.PMT_PID, section + self._crc32(section).to_bytes(4, "big"))

    def _pes(self, data: bytes, pts: int, dts: int, duration: int) -> bytes:
        pts90 = max(0, int(pts)) * 90000 // self.fps
        dts90 = max(0, int(dts)) * 90000 // self.fps
        pts_dts = self._pts_bytes(0x30 if pts90 != dts90 else 0x20, pts90)
        if pts90 != dts90:
            pts_dts += self._pts_bytes(0x10, dts90)
        # PES flags: byte 1 marks '10' (MPEG-2 PES); byte 2's top two bits are
        # PTS_DTS_flags ('10' = PTS only, '11' = PTS+DTS). A 0x00 here tells
        # FFmpeg no timestamps are present, so the PTS bytes below are ignored
        # and every packet arrives with unset timestamps.
        pts_dts_flags = 0xC0 if pts90 != dts90 else 0x80
        header = (
            b"\x00\x00\x01\xE0\x00\x00\x80"
            + bytes([pts_dts_flags, len(pts_dts)])
            + pts_dts
        )
        return header + data

    def _packetize(self, payload: bytes, pid: int, *, pcr90: int | None = None) -> bytes:
        output = bytearray()
        offset = 0
        first = True
        total = len(payload)
        while offset < total:
            remaining = total - offset
            include_pcr = first and pcr90 is not None
            # Max payload bytes when an adaptation field is present at all.
            # A PCR-bearing packet reserves 1 length byte + 1 flags byte + 6
            # PCR bytes = 8 bytes, leaving 176. Otherwise an adaptation field
            # can be as small as the single length byte.
            max_payload = 176 if include_pcr else 184
            chunk = min(remaining, max_payload)
            needs_adaptation = include_pcr or chunk < 184
            adaptation = None
            if needs_adaptation:
                pcr_bytes = b""
                flags = 0
                if include_pcr:
                    pcr = max(0, int(pcr90)) * 300
                    pcr_bytes = bytes([
                        (pcr >> 25) & 0xFF, (pcr >> 17) & 0xFF,
                        (pcr >> 9) & 0xFF, (pcr >> 1) & 0xFF,
                        ((pcr & 1) << 7) | 0x7E, 0x00,
                    ])
                    flags = 0x10
                # adaptation_field_length is the count of bytes following the
                # length byte; it may legitimately be 0 (payload exactly 183
                # bytes uses just the length byte, no flags/stuffing).
                adaptation_length = 183 - chunk
                if include_pcr and adaptation_length < 7:
                    raise RuntimeError("invalid MPEG-TS adaptation field size")
                if adaptation_length < 0:
                    raise RuntimeError("invalid MPEG-TS adaptation field size")
                if adaptation_length == 0:
                    adaptation = bytes([0])
                else:
                    stuffing = adaptation_length - 1 - len(pcr_bytes)
                    if stuffing < 0:
                        raise RuntimeError("invalid MPEG-TS adaptation field size")
                    adaptation = (
                        bytes([adaptation_length, flags])
                        + pcr_bytes
                        + bytes([0xFF]) * stuffing
                    )
            output.extend(self._ts_header(pid, payload_start=first, adaptation=adaptation))
            if adaptation is not None:
                output.extend(adaptation)
            output.extend(payload[offset:offset + chunk])
            offset += chunk
            first = False
        return bytes(output)

    def wrap(self, packet: Any) -> bytes:
        data = bytes(packet.data)
        if not data:
            return b""
        pts90 = max(0, int(packet.pts)) * 90000 // self.fps
        output = bytearray()
        if not self._started:
            output.extend(self._pat())
            output.extend(self._pmt())
            self._started = True
        output.extend(self._packetize(self._pes(data, packet.pts, packet.dts, packet.duration), self.VIDEO_PID, pcr90=pts90))
        return bytes(output)


class PyNvSrtVideoOutput:
    """Mux PyNvVideoCodec packets with optional PCM audio through FFmpeg."""

    def __init__(
        self,
        encoder: Any,
        ffmpeg_path: str,
        srt_url: str | None = None,
        *,
        codec: str = "h264",
        fps: int = 30,
        audio_url: str | None = None,
        audio_delay: float = 0.0,
        audio_codec: str = "libopus",
        output_args: list[str] | None = None,
        creationflags: int = 0,
    ):
        self.encoder = encoder
        self._timestamped_input = callable(getattr(encoder, "encode_timed", None))
        self._timestamp_muxer = (
            H264MpegTsTimestampMuxer(fps=fps)
            if self._timestamped_input
            else None
        )
        if output_args is None:
            if not srt_url:
                raise ValueError("srt_url or output_args is required")
            output_args = ["-f", "mpegts", srt_url]
        command = [
            str(ffmpeg_path),
            "-hide_banner",
            "-loglevel",
            "warning",
            # PyNv packets are Annex-B bytes without AVPacket PTS/DTS.
            # Generate a monotonic video timeline before RTSP interleaving
            # with the live Opus input.
            "-fflags",
            "+nobuffer+genpts",
            "-flags",
            "low_delay",
            "-probesize",
            "64",
            "-analyzeduration",
            "0",
            # The PyNv pipe carries Annex-B bytes only; bind each demuxed
            # video packet to the live clock so RTSP never receives stream 0
            # packets without PTS/DTS.
            "-use_wallclock_as_timestamps",
            "1",
            "-f",
            "mpegts" if self._timestamped_input else (
                "hevc" if codec.casefold() in {"hevc", "h265"} else "h264"
            ),
            *([] if self._timestamped_input else ["-r", str(max(1, int(fps)))]),
            "-i",
            "pipe:0",
        ]
        if audio_url:
            command.extend(
                [
                    "-thread_queue_size",
                    "1024",
                    "-itsoffset",
                    str(float(audio_delay)),
                    "-f",
                    "s16le",
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    "-i",
                    audio_url,
                ]
            )
        command.extend(["-map", "0:v:0"])
        if audio_url:
            command.extend(["-map", "1:a:0"])
        command.extend(["-c:v", "copy", "-fps_mode", "cfr"])
        if audio_url:
            if audio_codec == "libopus":
                # Same timeline strategy as the shared FFmpeg path (the
                # Windows soundcard fix): the s16le/UDP audio input must not
                # use the demuxer -use_wallclock_as_timestamps option (it
                # silences the whole audio chain on the bundled FFmpeg build),
                # so the audio PTS are re-anchored to the same wall-clock base
                # as the video input with asetpts=RTCTIME. Order matters:
                # asetpts must run BEFORE aresample (asetpts after aresample
                # and asetpts alone both yield an empty audio stream). The
                # -itsoffset audio delay is folded into the RTCTIME offset
                # because asetpts overwrites the demuxer PTS that the offset
                # shifted.
                delay_us = int(round(float(audio_delay) * 1e6))
                command.extend(
                    [
                        "-af",
                        f"asetpts=RTCTIME{delay_us:+d},aresample=async=1",
                        "-c:a",
                        "libopus",
                        "-ar",
                        "48000",
                        "-ac",
                        "2",
                        "-b:a",
                        "96k",
                    ]
                )
            else:
                command.extend(["-c:a", "aac", "-ar", "48000", "-b:a", "128k"])
        else:
            command.append("-an")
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
                *output_args,
            ]
        )
        self.command = command
        self._stderr_tail = deque(maxlen=40)
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=int(creationflags),
        )
        self._stderr_thread = None
        stderr = getattr(self.process, "stderr", None)
        if stderr is not None:
            self._stderr_thread = threading.Thread(
                target=self._drain_stderr,
                args=(stderr,),
                name="NativeNvencMuxLog",
                daemon=True,
            )
            self._stderr_thread.start()
        print(
            "[DirectSbsStream] NativeNVENC mux active: "
            f"audio={'enabled' if audio_url else 'disabled'} "
            f"audio_codec={audio_codec if audio_url else 'none'} "
            f"audio_input={audio_url or 'none'}",
            flush=True,
        )

    def _drain_stderr(self, stderr) -> None:
        try:
            for raw_line in iter(stderr.readline, b""):
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                self._stderr_tail.append(line)
                print(f"[DirectSbsStream] NativeNVENC mux: {line}", flush=True)
        except (OSError, ValueError):
            return

    def submit_cuda_frame(self, frame: Any) -> None:
        if self.process.poll() is not None:
            raise RuntimeError(
                f"NVENC packet muxer exited with code {self.process.returncode}"
            )
        if self.process.stdin is None:
            raise RuntimeError("NVENC packet muxer stdin is unavailable")
        if self._timestamped_input:
            for packet in self.encoder.encode_timed(frame):
                transport_packet = self._timestamp_muxer.wrap(packet)
                if transport_packet:
                    self.process.stdin.write(transport_packet)
        else:
            packet = self.encoder.encode(frame)
            if packet:
                self.process.stdin.write(packet)
        self.process.stdin.flush()

    def close(self) -> None:
        try:
            if self.process.poll() is None:
                if self._timestamped_input:
                    for packet in self.encoder.flush_timed():
                        transport_packet = self._timestamp_muxer.wrap(packet)
                        if transport_packet and self.process.stdin is not None:
                            self.process.stdin.write(transport_packet)
                else:
                    tail = self.encoder.flush()
                    if tail and self.process.stdin is not None:
                        self.process.stdin.write(tail)
                if self.process.stdin is not None:
                    self.process.stdin.flush()
        finally:
            if self.process.stdin is not None:
                try:
                    self.process.stdin.close()
                except (BrokenPipeError, OSError):
                    pass
            if self.process.poll() is None:
                try:
                    self.process.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    self.process.terminate()
                    self.process.wait(timeout=3.0)
            close_encoder = getattr(self.encoder, "close", None)
            if callable(close_encoder):
                close_encoder()
