"""Native AVFoundation/VideoToolbox playback with retained GPU frames."""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

_NATIVE_DIR = Path(__file__).resolve().parent
_SOURCE = _NATIVE_DIR / "macos_media_player.mm"
_HEADER = _NATIVE_DIR / "macos_media_player.h"
_MKV_SOURCE = _NATIVE_DIR / "macos_media_mkv.mm"
_MKV_HEADER = _NATIVE_DIR / "macos_media_mkv.h"
_LIBRARIES: dict[bool, ctypes.CDLL] = {}
_LIBRARY_LOCK = threading.Lock()
_MATROSKA_SUFFIXES = {".mkv", ".mk3d"}


def _ffmpeg_sdk() -> Path:
    """Directory of the bundled FFmpeg headers and libraries, unpacked if needed."""
    runtime_root = Path(
        os.environ.get(
            "D2S_STREAMING_RUNTIME_DIR",
            Path(__file__).resolve().parents[2] / "streaming" / "rtmp",
        )
    )
    sdk = runtime_root / "ffmpeg"
    if not (sdk / "include" / "libavformat").is_dir():
        from ..media import _unpack_bundled_ffmpeg

        _unpack_bundled_ffmpeg(runtime_root)
    if not (sdk / "include" / "libavformat").is_dir() or not (sdk / "lib").is_dir():
        raise RuntimeError("MKV playback requires the bundled FFmpeg libraries")
    return sdk


def _cache_path(ffmpeg_sdk: Path | None = None) -> Path:
    override = os.environ.get("D2S_MEDIA_NATIVE_CACHE")
    root = (
        Path(override).expanduser()
        if override
        else Path.home() / "Library" / "Caches" / "desktop2stereo" / "media"
    )
    content = _SOURCE.read_bytes() + _HEADER.read_bytes()
    name = "libd2s_media"
    if ffmpeg_sdk is not None:
        # The library path is linked into the build, so it is part of the key.
        content += _MKV_SOURCE.read_bytes() + _MKV_HEADER.read_bytes() + str(ffmpeg_sdk).encode()
        name = "libd2s_media_mkv"
    digest = hashlib.sha256(content).hexdigest()[:16]
    return root / f"{name}-{platform.machine()}-{digest}.dylib"


def _build_library(ffmpeg_sdk: Path | None = None) -> tuple[Path, str | None]:
    if platform.system() != "Darwin":
        raise RuntimeError("native AVFoundation media playback is available only on macOS")
    clang = shutil.which("clang++")
    if clang is None:
        raise RuntimeError("clang++ is unavailable for the native AVFoundation media bridge")
    target = _cache_path(ffmpeg_sdk)
    if target.is_file():
        return target, None
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="d2s-media-") as temporary_dir:
        temporary = Path(temporary_dir) / target.name
        command = [
            clang,
            "-std=c++11",
            "-fobjc-arc",
            "-ObjC++",
            "-dynamiclib",
            "-O3",
            "-mmacosx-version-min=13.0",
            str(_SOURCE),
            "-framework",
            "AVFoundation",
            "-framework",
            "CoreMedia",
            "-framework",
            "CoreVideo",
            "-framework",
            "VideoToolbox",
            "-framework",
            "Foundation",
            "-o",
            str(temporary),
        ]
        if ffmpeg_sdk is not None:
            library_dir = str(ffmpeg_sdk / "lib")
            command[command.index("-o") : command.index("-o")] = [
                str(_MKV_SOURCE),
                "-DD2S_WITH_FFMPEG",
                "-D__STDC_CONSTANT_MACROS",
                f"-I{ffmpeg_sdk / 'include'}",
                f"-L{library_dir}",
                "-lavformat",
                "-lavcodec",
                "-lavutil",
                "-lswresample",
                f"-Wl,-rpath,{library_dir}",
            ]
        try:
            sdk = subprocess.run(
                ["xcrun", "--sdk", "macosx", "--show-sdk-path"],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            sdk = ""
        if sdk:
            command[command.index(str(_SOURCE)) : command.index(str(_SOURCE))] = [
                "-isysroot",
                sdk,
            ]
        result = subprocess.run(command, check=False, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"native AVFoundation media bridge build failed: {result.stderr.strip()}"
            )
        if not temporary.is_file():
            raise RuntimeError("native AVFoundation media bridge produced no dylib")
        os.replace(temporary, target)
    return target, None


def _load_library(matroska: bool = False):
    if matroska in _LIBRARIES:
        return _LIBRARIES[matroska]
    with _LIBRARY_LOCK:
        if matroska in _LIBRARIES:
            return _LIBRARIES[matroska]
        path, _reason = _build_library(_ffmpeg_sdk() if matroska else None)
        library = ctypes.CDLL(str(path))
        library.d2s_media_player_create.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        library.d2s_media_player_create.restype = ctypes.c_void_p
        library.d2s_media_player_copy_frame.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_double),
        ]
        library.d2s_media_player_copy_frame.restype = ctypes.c_int32
        library.d2s_media_player_release_frame.argtypes = [ctypes.c_void_p]
        library.d2s_media_player_set_playing.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        library.d2s_media_player_set_playing.restype = ctypes.c_int32
        library.d2s_media_player_seek.argtypes = [ctypes.c_void_p, ctypes.c_double]
        library.d2s_media_player_seek.restype = ctypes.c_int32
        library.d2s_media_player_set_audio.argtypes = [
            ctypes.c_void_p,
            ctypes.c_double,
            ctypes.c_int32,
        ]
        library.d2s_media_player_set_audio.restype = ctypes.c_int32
        library.d2s_media_player_position.argtypes = [ctypes.c_void_p]
        library.d2s_media_player_position.restype = ctypes.c_double
        library.d2s_media_player_duration.argtypes = [ctypes.c_void_p]
        library.d2s_media_player_duration.restype = ctypes.c_double
        library.d2s_media_player_status.argtypes = [ctypes.c_void_p]
        library.d2s_media_player_status.restype = ctypes.c_int32
        library.d2s_media_player_video_backend.argtypes = [ctypes.c_void_p]
        library.d2s_media_player_video_backend.restype = ctypes.c_char_p
        library.d2s_media_player_last_error.argtypes = [ctypes.c_void_p]
        library.d2s_media_player_last_error.restype = ctypes.c_char_p
        library.d2s_media_player_destroy.argtypes = [ctypes.c_void_p]
        library.d2s_media_player_destroy.restype = None
        _LIBRARIES[matroska] = library
        return library


class NativeMediaFrame:
    """Retained AVFoundation pixel buffer held until the native consumer releases it."""

    resource_kind = "avfoundation_cv_pixel_buffer"
    resource_format = "P010_10Bit"

    def __init__(
        self,
        library,
        pixel_buffer: int,
        presentation_time: float,
        hdr: bool,
        decode_backend: str,
    ):
        self._library = library
        self._pixel_buffer = ctypes.c_void_p(pixel_buffer)
        self.pixel_buffer_pointer = int(pixel_buffer)
        self.presentation_time = float(presentation_time)
        self.callback_time = None
        self.decode_backend = decode_backend
        self.frame_status = decode_backend
        self.format = "P010_10Bit" if hdr else "BGRA8Unorm"
        self.resource_format = self.format

    def release(self) -> None:
        pixel_buffer, self._pixel_buffer = self._pixel_buffer, None
        self.pixel_buffer_pointer = 0
        if pixel_buffer:
            self._library.d2s_media_player_release_frame(pixel_buffer)

    def __del__(self):
        self.release()


class MacOSMediaPlayer:
    def __init__(
        self,
        path: str,
        *,
        hdr: bool,
        audio_enabled: bool,
        output_size: tuple[int, int] | None = None,
    ):
        self._handle = None
        self.output_size = output_size
        width, height = output_size or (0, 0)
        self._library = _load_library(Path(path).suffix.casefold() in _MATROSKA_SUFFIXES)
        error = ctypes.create_string_buffer(1024)
        handle = self._library.d2s_media_player_create(
            str(Path(path).expanduser().resolve()).encode("utf-8"),
            int(hdr),
            int(audio_enabled),
            int(width),
            int(height),
            error,
            len(error),
        )
        if not handle:
            message = error.value.decode(errors="replace")
            raise RuntimeError(message or "AVFoundation media player creation failed")
        self._handle = ctypes.c_void_p(handle)
        self.hdr = bool(hdr)

    def copy_frame(self) -> NativeMediaFrame | None:
        handle = self._require_handle()
        pixel_buffer = ctypes.c_void_p()
        presentation_time = ctypes.c_double()
        result = self._library.d2s_media_player_copy_frame(
            handle, ctypes.byref(pixel_buffer), ctypes.byref(presentation_time)
        )
        if result == 0:
            return None
        if result < 0:
            raw_error = self._library.d2s_media_player_last_error(handle)
            message = raw_error.decode(errors="replace") if raw_error else "AVPlayer frame failed"
            raise RuntimeError(message)
        raw_backend = self._library.d2s_media_player_video_backend(handle)
        decode_backend = (
            raw_backend.decode(errors="replace")
            if raw_backend
            else "avfoundation-unknown"
        )
        return NativeMediaFrame(
            self._library,
            int(pixel_buffer.value),
            float(presentation_time.value),
            self.hdr,
            decode_backend,
        )

    @property
    def position(self) -> float:
        return float(self._library.d2s_media_player_position(self._require_handle()))

    @property
    def duration(self) -> float:
        return float(self._library.d2s_media_player_duration(self._require_handle()))

    @property
    def status(self) -> int:
        return int(self._library.d2s_media_player_status(self._require_handle()))

    def set_playing(self, playing: bool) -> None:
        self._check(self._library.d2s_media_player_set_playing(
            self._require_handle(), int(bool(playing))
        ))

    def seek(self, position: float) -> None:
        self._check(self._library.d2s_media_player_seek(
            self._require_handle(), float(position)
        ))

    def set_audio(self, volume: float, muted: bool) -> None:
        self._check(self._library.d2s_media_player_set_audio(
            self._require_handle(), float(volume), int(bool(muted))
        ))

    def _require_handle(self):
        if not self._handle:
            raise RuntimeError("AVFoundation media player is closed")
        return self._handle

    @staticmethod
    def _check(result: int) -> None:
        if result != 0:
            raise RuntimeError("AVFoundation media player control failed")

    def close(self) -> None:
        handle, self._handle = self._handle, None
        if handle:
            self._library.d2s_media_player_destroy(handle)

    def __del__(self):
        self.close()
