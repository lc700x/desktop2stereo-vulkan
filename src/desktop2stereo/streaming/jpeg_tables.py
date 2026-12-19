"""Static metadata for the portable GPU baseline JPEG encoder.

All descriptors are set=0, std430 storage buffers. All push fields are uint32.
Run passes in order with compute-write -> compute-read barriers:

* coeff: input uint[], quant uint[128], output int[MCUs*192]. Push width,
  height, input_stride_words, input_format (0 packed R|G<<8|B<<16;
  1 HWC RGB float32 0..255; 2 HWC RGBA float32 0..1). Dispatch (MCUsX, MCUsY, 3).
* entropy: coefficients, huffman uint[1024], scratch uint[MCUs*512],
  lengths uint[MCUs]. Push mcu_count. Dispatch (ceil(MCUs/64), 1, 1).
* offsets: lengths, offsets uint[MCUs+1], result uint[2]. Push mcu_count,
  header_bytes, output_capacity_bytes. Dispatch (1, 1, 1).
* assemble: header uint[header_bytes] (one byte per word), scratch, offsets,
  result, packed output uint[ceil(capacity/4)]. Same push as offsets.
  Dispatch (ceil(capacity/256), 1, 1). Each invocation owns one output word.

Result is (total_bytes, status): 0 success, 1 capacity exceeded, 2 invalid
segment. Offsets include header size; terminal offset precedes EOI. Scratch
is packed little-endian, 2048 BYTES per MCU. Quant and coefficients are natural
row-major order; Huffman words are length<<16|code, in DC-Y/AC-Y/DC-C/AC-C
order, 256 words each. Restart interval is one 8x8 Y/Cb/Cr MCU (4:4:4).
No CPU pixel, coefficient, or entropy processing is performed here.
"""

import struct
from dataclasses import dataclass

SEGMENT_BYTES = 2048
SEGMENT_WORDS = SEGMENT_BYTES // 4
ZIGZAG = (
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56,
    57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31,
    39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
)
_LUMA = (
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
)
_CHROMA = (
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
)
# ITU-T T.81 Annex K example Huffman tables, widely used by baseline encoders.
_DC_Y_COUNTS = bytes.fromhex('00010501010101010100000000000000')
_DC_C_COUNTS = bytes.fromhex('00030101010101010101010000000000')
_AC_Y_COUNTS = bytes.fromhex('0002010303020403050504040000017d')
_AC_C_COUNTS = bytes.fromhex('00020102040403040705040400010277')
_DC_VALUES = bytes(range(12))
_AC_Y_VALUES = bytes.fromhex(
    '01020300041105122131410613516107227114328191a1082342b1c11552d1f0'
    '2433627282090a161718191a25262728292a3435363738393a434445464748494a'
    '535455565758595a636465666768696a737475767778797a838485868788898a'
    '92939495969798999aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9ca'
    'd2d3d4d5d6d7d8d9dae1e2e3e4e5e6e7e8e9eaf1f2f3f4f5f6f7f8f9fa'
)
_AC_C_VALUES = bytes.fromhex(
    '000102031104052131061241510761711322328108144291a1b1c109233352f0'
    '156272d10a162434e125f11718191a262728292a35363738393a434445464748494a'
    '535455565758595a636465666768696a737475767778797a82838485868788898a'
    '92939495969798999aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9ca'
    'd2d3d4d5d6d7d8d9dae2e3e4e5e6e7e8e9eaf2f3f4f5f6f7f8f9fa'
)
_HUFFMAN = (
    (0x00, _DC_Y_COUNTS, _DC_VALUES), (0x10, _AC_Y_COUNTS, _AC_Y_VALUES),
    (0x01, _DC_C_COUNTS, _DC_VALUES), (0x11, _AC_C_COUNTS, _AC_C_VALUES),
)


def _canonical(counts: bytes, values: bytes) -> tuple[int, ...]:
    if len(counts) != 16 or sum(counts) != len(values) or len(set(values)) != len(values):
        raise ValueError('Invalid Huffman table')
    words = [0] * 256
    code = index = 0
    for length, count in enumerate(counts, 1):
        for _ in range(count):
            if code >= (1 << length) - 1:
                raise ValueError('Oversubscribed Huffman table or forbidden all-ones code')
            words[values[index]] = (length << 16) | code
            index += 1
            code += 1
        code <<= 1
    return tuple(words)


def _marker(marker: int, payload: bytes) -> bytes:
    return bytes((255, marker)) + struct.pack('>H', len(payload) + 2) + payload


@dataclass(frozen=True)
class JpegTables:
    width: int
    height: int
    quality: int
    header: bytes
    quant_words: tuple[int, ...]
    huffman_words: tuple[int, ...]

    @property
    def header_words(self) -> tuple[int, ...]:
        return tuple(self.header)

    @property
    def mcu_count(self) -> int:
        return ((self.width + 7) // 8) * ((self.height + 7) // 8)

    @property
    def output_capacity_bytes(self) -> int:
        return len(self.header) + self.mcu_count * SEGMENT_BYTES + 2


def quantization_tables(quality: int) -> tuple[int, ...]:
    """Return 128 natural-order quantizers (Y then shared Cb/Cr)."""
    if type(quality) is not int or not 1 <= quality <= 100:
        raise ValueError('JPEG quality must be an integer in 1..100')
    scale = 5000 // quality if quality < 50 else 200 - 2 * quality
    return tuple(max(1, min(255, (v * scale + 50) // 100)) for v in _LUMA + _CHROMA)


def huffman_table_words() -> tuple[int, ...]:
    """Return DC-Y, AC-Y, DC-C, AC-C tables, each indexed by byte symbol."""
    return tuple(word for _, counts, values in _HUFFMAN for word in _canonical(counts, values))


def build_jpeg_header(width: int, height: int, quality: int = 90) -> bytes:
    """Return SOI through SOS inclusive, with baseline 4:4:4 and DRI=1."""
    return build_jpeg_tables(width, height, quality).header


def build_jpeg_tables(width: int, height: int, quality: int = 90) -> JpegTables:
    """Build upload-ready metadata; dimensions 1..65535, integral quality 1..100.

    Caller must additionally enforce device storage-buffer and dispatch limits.
    The uint32 ABI limits the conservative output capacity to <2**32-3 bytes.
    """
    if any(type(v) is not int for v in (width, height, quality)):
        raise ValueError('Dimensions and quality must be integers')
    if not (1 <= width <= 65535 and 1 <= height <= 65535):
        raise ValueError('JPEG dimensions must be in 1..65535')
    quant = quantization_tables(quality)
    header = b'\xff\xd8'
    header += _marker(0xE0, b'JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00')
    header += _marker(0xDB, b''.join(bytes((t,)) + bytes(quant[t * 64 + k] for k in ZIGZAG) for t in range(2)))
    header += _marker(0xC0, struct.pack('>BHHB', 8, height, width, 3) + bytes((1, 0x11, 0, 2, 0x11, 1, 3, 0x11, 1)))
    header += _marker(0xC4, b''.join(bytes((t,)) + counts + values for t, counts, values in _HUFFMAN))
    header += _marker(0xDD, b'\x00\x01')
    header += _marker(0xDA, bytes((3, 1, 0, 2, 0x11, 3, 0x11, 0, 63, 0)))
    huffman = huffman_table_words()
    result = JpegTables(width, height, quality, header, quant, huffman)
    if result.output_capacity_bytes > 0xFFFFFFFC:
        raise ValueError('Conservative JPEG output bound exceeds uint32 ABI')
    return result
