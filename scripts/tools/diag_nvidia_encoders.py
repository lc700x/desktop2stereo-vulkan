"""Diagnose which dependent DLL breaks the NVIDIA RTMP encoder chain.

Loads every statically-imported dependency of the two NVIDIA GPU video
encoders individually and reports the exact LoadLibrary Win32 error, so the
missing module is identified instead of guessed.
"""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load(name_or_path: str) -> tuple[int, str]:
    k32 = ctypes.windll.kernel32
    k32.LoadLibraryExW.restype = ctypes.c_void_p
    k32.LoadLibraryExW.argtypes = [ctypes.c_wchar_p, ctypes.c_void_p, ctypes.c_uint]
    handles = []
    try:
        for d in ("C:/Windows/System32",
                  str(ROOT / "src/desktop2stereo/streaming/rtmp/ffmpeg/bin"),
                  str(ROOT / "src/python3_cuda/Lib/site-packages/PyNvVideoCodec"),
                  str(ROOT / "src/python3_cuda/Lib/site-packages/nvidia/cuda_runtime/bin")):
            if Path(d).is_dir():
                handles.append(os.add_dll_directory(d))
        h = k32.LoadLibraryExW(name_or_path, None, 0)
        if h:
            return 0, "LOADED"
        err = k32.GetLastError()
        return err, {
            126: "a transitive dependent DLL is missing",
            127: "an imported function symbol is missing",
            1402: "file locked by another process",
            1418: "path not found",
            1260: "DllMain initialization failed",
            1435: "integrity verification failed",
        }.get(err, f"Win32 {err}")
    finally:
        for h in handles:
            h.close()


def main() -> int:
    pydir = ROOT / "src/python3_cuda/Lib/site-packages/PyNvVideoCodec"
    fbin = ROOT / "src/desktop2stereo/streaming/rtmp/ffmpeg/bin"
    cudart = ROOT / "src/python3_cuda/Lib/site-packages/nvidia/cuda_runtime/bin"
    print(f"python: {sys.executable}")
    print("== PyNvVideoCodec pyd dependencies ==")
    for dep in ("nvcuda.dll", "cudart64_12.dll", "MSVCP140.dll", "VCRUNTIME140.dll",
                "api-ms-win-crt-heap-l1-1-0.dll",
                str(pydir / "avformat-62.dll"), str(pydir / "avutil-60.dll")):
        err, note = _load(dep)
        print(f"  {Path(dep).name:28s} -> {note}" + ("" if not err else f"  [err {err}]"))
    print("== bridge DLL dependencies ==")
    for dep in ("vulkan-1.dll", "msvcrt.dll",
                str(fbin / "libstdc++-6.dll"), str(fbin / "libgcc_s_seh-1.dll"),
                str(fbin / "libwinpthread-1.dll"),
                str(fbin / "avcodec-63.dll"), str(fbin / "avutil-61.dll")):
        err, note = _load(dep)
        print(f"  {Path(dep).name:28s} -> {note}" + ("" if not err else f"  [err {err}]"))
    print("== the two failing binaries themselves ==")
    for pyd in sorted(pydir.glob("PyNvVideoCodec_*.pyd")):
        err, note = _load(str(pyd))
        print(f"  {pyd.name:42s} -> {note}" + ("" if not err else f"  [err {err}]"))
    err, note = _load(str(ROOT / "src/desktop2stereo/streaming/vulkan_ffmpeg_bridge/windows/d2s_vulkan_ffmpeg_bridge.dll"))
    print(f"  d2s_vulkan_ffmpeg_bridge.dll            -> {note}" + ("" if not err else f"  [err {err}]"))
    print("== PyNv import with cudart bin registered ==")
    try:
        os.add_dll_directory(str(cudart))
        import PyNvVideoCodec  # noqa: F401
        print("  import PyNvVideoCodec OK")
    except Exception as exc:
        print(f"  import FAILED: {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
