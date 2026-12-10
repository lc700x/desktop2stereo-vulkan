"""Cap room GLB texture sizes so a large 3D room cannot exhaust the GPU.

The shipped 3D rooms carry textures up to 8192x8192. Filament uploads a decoded
RGBA image with a full mipmap chain, so ``3d_artemis`` alone costs about 1.7 GB
of VRAM; on a GPU that also runs the depth model and the capture pipeline that
turns into driver paging and single-digit frame rates. The room is background
geometry seen from a couple of metres away, so downscaling only its textures
removes that pressure while the screen texture, the geometry, the materials and
the lighting stay exactly as authored.
"""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path

from PIL import Image

GLB_MAGIC = 0x46546C67
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942

# 2048 keeps a wall texture crisp at arm's length in a room that is normally
# viewed from two metres away, while cutting the VRAM of an 8192 texture by 16x.
DEFAULT_ROOM_TEXTURE_CAP = 2048
# A room whose textures would still exceed this budget is dropped one tier so a
# single environment cannot push the depth and capture pipelines out of VRAM.
ROOM_TEXTURE_BUDGET_BYTES = 512 * 1024 * 1024
# ROCm shares the same physical GPU with the Vulkan compositor and the depth
# model on the Windows capture path. 3d_bedroom needs ~349 MiB at the 1K tier,
# which is enough to trigger a HIP launch failure after a 4K room switch on a
# 4 GB-class adapter. Keep the tighter ceiling limited to the ROCm path so
# other backends retain the authored 2K room textures.
ROCM_ROOM_TEXTURE_BUDGET_BYTES = 256 * 1024 * 1024
REDUCED_ROOM_TEXTURE_CAP = 1024
_JPEG_QUALITY = 92


def _read_chunks(data: bytes) -> tuple[dict, bytes]:
    if len(data) < 20:
        raise ValueError("GLB is too short")
    magic, version, total = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC or version != 2 or total > len(data):
        raise ValueError("not a glTF 2.0 binary container")
    offset = 12
    document = None
    binary = b""
    while offset + 8 <= total:
        length, kind = struct.unpack_from("<II", data, offset)
        payload = data[offset + 8:offset + 8 + length]
        offset += 8 + length
        if kind == CHUNK_JSON:
            document = json.loads(payload.decode("utf-8"))
        elif kind == CHUNK_BIN:
            binary = payload
    if document is None:
        raise ValueError("GLB has no JSON chunk")
    return document, binary


def _build_glb(document: dict, binary: bytes) -> bytes:
    payload = json.dumps(document, separators=(",", ":")).encode("utf-8")
    payload += b" " * ((4 - len(payload) % 4) % 4)
    body = struct.pack("<II", len(payload), CHUNK_JSON) + payload
    if binary:
        padded = bytes(binary) + b"\x00" * ((4 - len(binary) % 4) % 4)
        body += struct.pack("<II", len(padded), CHUNK_BIN) + padded
    return struct.pack("<III", GLB_MAGIC, 2, 12 + len(body)) + body


def _has_alpha(image: Image.Image) -> bool:
    if image.mode not in ("RGBA", "LA", "PA"):
        return False
    try:
        return image.getchannel("A").getextrema() != (255, 255)
    except (ValueError, OSError):
        return True


def _encode(image: Image.Image, mime_type: str) -> tuple[bytes, str]:
    buffer = io.BytesIO()
    # Opaque room textures become JPEG so the rewritten asset does not grow
    # past the original, which was shipped with aggressive encoding. Alpha is
    # kept only where the source actually uses it.
    if not _has_alpha(image):
        image.convert("RGB").save(buffer, format="JPEG", quality=_JPEG_QUALITY)
        return buffer.getvalue(), "image/jpeg"
    if image.mode not in ("RGB", "RGBA", "L", "LA"):
        image = image.convert("RGBA")
    image.save(buffer, format="PNG", compress_level=3)
    return buffer.getvalue(), "image/png"


def _downscale(data: bytes, cap: int) -> tuple[bytes, str] | None:
    """Return re-encoded bytes when the source exceeds the cap, else None."""
    with Image.open(io.BytesIO(data)) as probe:
        width, height = probe.size
        mime_type = "image/jpeg" if probe.format == "JPEG" else "image/png"
        if max(width, height) <= cap:
            return None
        # JPEG decoders can emit a reduced image directly, which keeps the
        # first room load fast for the largest textures.
        if mime_type == "image/jpeg":
            probe.draft("RGB", (cap, cap))
        probe.load()
        image = probe
        if max(image.size) > cap:
            scale = cap / float(max(image.size))
            image = image.resize(
                (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
                Image.Resampling.LANCZOS,
            )
        return _encode(image, mime_type)


def room_texture_budget(glb: bytes, *, cap: int = DEFAULT_ROOM_TEXTURE_CAP) -> tuple[bytes, dict]:
    """Downscale oversized room textures inside a GLB and report what changed."""
    stats: dict[str, object] = {
        "cap": int(cap),
        "images": 0,
        "resized": 0,
        "largest": 0,
        "encoded_before": len(glb),
        "encoded_after": len(glb),
    }
    if cap <= 0 or len(glb) < 20:
        return glb, stats
    try:
        document, binary = _read_chunks(glb)
    except (ValueError, struct.error, json.JSONDecodeError):
        return glb, stats
    images = document.get("images") or []
    views = document.get("bufferViews") or []
    stats["images"] = len(images)
    if not binary or not images or not views:
        return glb, stats

    appended = bytearray()
    changed = False
    for image in images:
        index = image.get("bufferView")
        if not isinstance(index, int) or not 0 <= index < len(views):
            continue
        view = views[index]
        start = int(view.get("byteOffset", 0))
        length = int(view.get("byteLength", 0))
        if length <= 0 or start + length > len(binary):
            continue
        source = binary[start:start + length]
        try:
            encoded = _downscale(source, int(cap))
        except (OSError, ValueError, Image.DecompressionBombError):
            continue
        if encoded is None:
            continue
        payload, mime_type = encoded
        while len(appended) % 4:
            appended.append(0)
        view["byteOffset"] = len(binary) + len(appended)
        view["byteLength"] = len(payload)
        image["mimeType"] = mime_type
        appended += payload
        changed = True
        stats["resized"] = int(stats["resized"]) + 1
        try:
            with Image.open(io.BytesIO(source)) as probe:
                stats["largest"] = max(int(stats["largest"]), max(probe.size))
        except (OSError, ValueError):
            pass
    if not changed:
        return glb, stats

    binary_out = bytes(binary) + bytes(appended)
    buffers = document.get("buffers") or []
    if buffers:
        buffers[0]["byteLength"] = len(binary_out)
    result = _build_glb(document, binary_out)
    stats["encoded_after"] = len(result)
    return result, stats


def texture_pixel_sizes(data: bytes) -> list[tuple[int, int]]:
    """Read embedded image dimensions from the container headers only."""
    try:
        document, binary = _read_chunks(data)
    except (ValueError, struct.error, json.JSONDecodeError):
        return []
    views = document.get("bufferViews") or []
    sizes: list[tuple[int, int]] = []
    for image in document.get("images") or []:
        index = image.get("bufferView")
        if not isinstance(index, int) or not 0 <= index < len(views):
            continue
        view = views[index]
        start = int(view.get("byteOffset", 0))
        length = int(view.get("byteLength", 0))
        if length <= 0 or start + length > len(binary):
            continue
        try:
            with Image.open(io.BytesIO(binary[start:start + length])) as probe:
                sizes.append((int(probe.width), int(probe.height)))
        except (OSError, ValueError, Image.DecompressionBombError):
            continue
    return sizes


def estimate_texture_bytes(
    sizes: list[tuple[int, int]], *, cap: int = DEFAULT_ROOM_TEXTURE_CAP
) -> int:
    """Estimate decoded RGBA VRAM including the mipmap chain."""
    total = 0
    for width, height in sizes:
        if cap > 0:
            scale = min(1.0, cap / float(max(width, height, 1)))
            width = max(1, int(width * scale))
            height = max(1, int(height * scale))
        total += width * height * 4 * 4 // 3
    return total


def choose_room_texture_cap(
    sizes: list[tuple[int, int]],
    *,
    preferred_cap: int = DEFAULT_ROOM_TEXTURE_CAP,
    budget_bytes: int = ROOM_TEXTURE_BUDGET_BYTES,
) -> int:
    """Pick the largest texture tier that keeps a room inside the VRAM budget."""
    if preferred_cap <= 0:
        return 0
    for tier in (preferred_cap, REDUCED_ROOM_TEXTURE_CAP, REDUCED_ROOM_TEXTURE_CAP // 2):
        tier = max(1, int(tier))
        if estimate_texture_bytes(sizes, cap=tier) <= budget_bytes:
            return tier
    return max(1, REDUCED_ROOM_TEXTURE_CAP // 2)


def _cache_path(source: Path, cap: int) -> Path:
    """Name one cache entry from the source identity and the applied tier."""
    try:
        stat = source.stat()
    except OSError:
        return Path()
    root = Path(__file__).resolve().parents[1] / "cache" / "room_textures"
    return root / f"{source.stem}-{stat.st_size}-{int(stat.st_mtime)}-{int(cap)}.glb"


def load_room_glb(
    path: str | Path,
    *,
    cap: int = DEFAULT_ROOM_TEXTURE_CAP,
    budget_bytes: int = ROOM_TEXTURE_BUDGET_BYTES,
) -> bytes:
    """Read a room GLB and apply the texture budget, reusing a disk cache."""
    source = Path(path)
    data = source.read_bytes()
    if cap <= 0:
        return data
    effective_cap = choose_room_texture_cap(
        texture_pixel_sizes(data), preferred_cap=cap, budget_bytes=budget_bytes
    )
    cache_path = _cache_path(source, effective_cap)
    try:
        if cache_path.is_file():
            cached = cache_path.read_bytes()
            if len(cached) > 20:
                return cached
    except OSError:
        cache_path = Path()
    rewritten, stats = room_texture_budget(data, cap=effective_cap)
    if not stats["resized"]:
        return rewritten
    print(
        "[OpenXRViewer] Room texture budget applied: "
        f"images={stats['resized']}/{stats['images']} cap={stats['cap']}px "
        f"largest={stats['largest']}px "
        f"bytes={stats['encoded_before'] / 1e6:.1f}MB->{stats['encoded_after'] / 1e6:.1f}MB",
        flush=True,
    )
    if cache_path == Path():
        return rewritten
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache_path.with_name(cache_path.name + ".tmp")
        temporary.write_bytes(rewritten)
        temporary.replace(cache_path)
    except OSError:
        pass
    return rewritten
