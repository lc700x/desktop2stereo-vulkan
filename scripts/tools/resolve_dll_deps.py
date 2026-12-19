"""Resolve every transitive DLL import of the three blocking runtime libs."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(r"f:\desktop2stereo-vulkan")
SEARCH = [
    "C:/Windows/System32",
    "C:/Windows",
    str(ROOT / "src/python3_cuda/Lib/site-packages/nvidia/cuda_runtime/bin"),
    str(ROOT / "src/python3_cuda/Lib/site-packages/PyNvVideoCodec"),
    str(ROOT / "src/desktop2stereo/streaming/rtmp/ffmpeg/bin"),
]


def make_finder():
    cache: dict[str, str | None] = {}

    def find(name: str) -> str | None:
        if name in cache:
            return cache[name]
        hit = None
        for d in SEARCH:
            p = Path(d) / name
            if p.is_file():
                hit = str(p)
                break
        if hit is None:
            for entry in os.environ.get("PATH", "").split(";"):
                entry = entry.strip()
                if entry:
                    p = Path(entry) / name
                    if p.is_file():
                        hit = str(p)
                        break
        cache[name] = hit
        return hit

    return find


def main() -> None:
    import pefile

    find = make_finder()
    targets = {
        "cudart64_12.dll": ROOT / "src/python3_cuda/Lib/site-packages/nvidia/cuda_runtime/bin/cudart64_12.dll",
        "avutil-61.dll": ROOT / "src/desktop2stereo/streaming/rtmp/ffmpeg/bin/avutil-61.dll",
        "avcodec-63.dll": ROOT / "src/desktop2stereo/streaming/rtmp/ffmpeg/bin/avcodec-63.dll",
    }
    for t, path in targets.items():
        print(f"==== {t} ====")
        if not path.is_file():
            print("   TARGET NOT FOUND")
            continue
        pe = pefile.PE(str(path))
        for entry in pe.DIRECTORY_ENTRY_IMPORT or []:
            dll = entry.dll.decode("utf-8", "replace")
            loc = find(dll)
            print(f"   {dll:30s} {loc if loc else '>>> MISSING <<<'}")


if __name__ == "__main__":
    main()
