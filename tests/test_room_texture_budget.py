"""Room GLB texture budget tests."""

from __future__ import annotations

import io
import json
import struct

from PIL import Image
from xr_viewer.room_texture_budget import (
    DEFAULT_ROOM_TEXTURE_CAP,
    ROCM_ROOM_TEXTURE_BUDGET_BYTES,
    ROOM_TEXTURE_BUDGET_BYTES,
    choose_room_texture_cap,
    estimate_texture_bytes,
    room_texture_budget,
    texture_pixel_sizes,
)


def _image_bytes(size: int, *, opaque: bool = True, fmt: str = "PNG") -> bytes:
    mode = "RGB" if opaque else "RGBA"
    image = Image.new(mode, (size, size), (90, 110, 130) if opaque else (90, 110, 130, 128))
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


def _build_glb(images: list[bytes], mime_type: str = "image/png") -> bytes:
    binary = bytearray()
    views = []
    for payload in images:
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(payload)})
        binary += payload
    document = {
        "asset": {"version": "2.0"},
        "images": [{"bufferView": index, "mimeType": mime_type} for index in range(len(images))],
        "bufferViews": views,
        "buffers": [{"byteLength": len(binary)}],
    }
    chunk = json.dumps(document, separators=(",", ":")).encode("utf-8")
    chunk += b" " * ((4 - len(chunk) % 4) % 4)
    body = struct.pack("<II", len(chunk), 0x4E4F534A) + chunk
    padded = bytes(binary) + b"\x00" * ((4 - len(binary) % 4) % 4)
    body += struct.pack("<II", len(padded), 0x004E4942) + padded
    return struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body


def test_oversized_room_images_are_downscaled_and_stay_readable() -> None:
    source = _build_glb([_image_bytes(64), _image_bytes(64)])

    rewritten, stats = room_texture_budget(source, cap=16)

    assert stats["resized"] == 2
    assert stats["largest"] == 64
    assert texture_pixel_sizes(rewritten) == [(16, 16), (16, 16)]
    # The container survives the rewrite: same magic, same image count.
    assert rewritten[:4] == b"glTF"
    document_length = struct.unpack_from("<I", rewritten, 12)[0]
    document = json.loads(rewritten[20:20 + document_length].decode("utf-8"))
    assert len(document["images"]) == 2


def test_small_room_images_are_left_alone() -> None:
    source = _build_glb([_image_bytes(16)])

    rewritten, stats = room_texture_budget(source, cap=DEFAULT_ROOM_TEXTURE_CAP)

    assert stats["resized"] == 0
    assert rewritten == source


def test_translucent_images_keep_png_and_opaque_images_become_jpeg() -> None:
    source = _build_glb([_image_bytes(64), _image_bytes(64, opaque=False)])

    rewritten, _stats = room_texture_budget(source, cap=16)

    document_length = struct.unpack_from("<I", rewritten, 12)[0]
    document = json.loads(rewritten[20:20 + document_length].decode("utf-8"))
    assert document["images"][0]["mimeType"] == "image/jpeg"
    assert document["images"][1]["mimeType"] == "image/png"


def test_budget_tier_drops_only_rooms_that_would_exceed_the_vram_budget() -> None:
    small = [(1024, 1024)] * 4
    huge = [(8192, 8192)] * 32

    assert choose_room_texture_cap(small) == DEFAULT_ROOM_TEXTURE_CAP
    assert choose_room_texture_cap(huge) < DEFAULT_ROOM_TEXTURE_CAP
    assert estimate_texture_bytes(huge, cap=choose_room_texture_cap(huge)) <= ROOM_TEXTURE_BUDGET_BYTES
    assert ROCM_ROOM_TEXTURE_BUDGET_BYTES < ROOM_TEXTURE_BUDGET_BYTES


def test_rocm_budget_drops_a_room_that_would_fit_the_default_budget() -> None:
    sizes = [(2048, 2048)] * 50

    assert choose_room_texture_cap(
        sizes, budget_bytes=ROOM_TEXTURE_BUDGET_BYTES
    ) == 1024
    assert choose_room_texture_cap(
        sizes, budget_bytes=ROCM_ROOM_TEXTURE_BUDGET_BYTES
    ) == 512


def test_disabled_cap_keeps_the_authored_asset() -> None:
    source = _build_glb([_image_bytes(64)])

    rewritten, stats = room_texture_budget(source, cap=0)

    assert rewritten == source
    assert stats["resized"] == 0
