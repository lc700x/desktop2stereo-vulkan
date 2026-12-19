"""CPU metadata/format checks; never create a GPU context."""

import io
import struct

import pytest

from desktop2stereo.streaming.jpeg_tables import (
    SEGMENT_BYTES,
    ZIGZAG,
    build_jpeg_header,
    build_jpeg_tables,
    huffman_table_words,
    quantization_tables,
)


def _markers(header):
    assert header[:2] == b'\xff\xd8'
    pos = 2
    markers = {}
    while pos < len(header):
        assert header[pos] == 255
        size = int.from_bytes(header[pos + 2:pos + 4], 'big')
        markers[header[pos + 1]] = header[pos + 4:pos + 2 + size]
        pos += 2 + size
    assert pos == len(header)
    return markers


@pytest.mark.parametrize('quality', [1, 25, 49, 50, 90, 100])
def test_header_and_upload_tables_agree(quality):
    tables = build_jpeg_tables(19, 9, quality)
    markers = _markers(tables.header)
    assert tables.header == build_jpeg_header(19, 9, quality)
    assert tables.header_words == tuple(tables.header)
    assert tables.quant_words == quantization_tables(quality)
    assert tables.huffman_words == huffman_table_words()
    assert tables.mcu_count == 6
    assert tables.output_capacity_bytes == len(tables.header) + 6 * SEGMENT_BYTES + 2
    assert markers[0xDD] == b'\x00\x01'
    assert markers[0xC0] == struct.pack('>BHHB', 8, 9, 19, 3) + bytes((1, 17, 0, 2, 17, 1, 3, 17, 1))
    dqt = markers[0xDB]
    for table in range(2):
        assert dqt[table * 65] == table
        assert tuple(dqt[table * 65 + 1:table * 65 + 65]) == tuple(
            tables.quant_words[table * 64 + k] for k in ZIGZAG
        )
    dht = markers[0xC4]
    pos = 0
    for table in range(4):
        assert dht[pos] == (0, 16, 1, 17)[table]
        counts = dht[pos + 1:pos + 17]
        symbols = dht[pos + 17:pos + 17 + sum(counts)]
        code = index = 0
        for size, count in enumerate(counts, 1):
            for _ in range(count):
                assert tables.huffman_words[table * 256 + symbols[index]] == (size << 16) | code
                assert code != (1 << size) - 1
                index += 1
                code += 1
            code <<= 1
        pos += 17 + len(symbols)
    assert pos == len(dht)


def test_quality_scaling_and_validation():
    assert quantization_tables(100) == (1,) * 128
    assert quantization_tables(50)[:8] == (16, 11, 10, 16, 24, 40, 51, 61)
    previous = quantization_tables(1)
    for q in range(2, 101):
        current = quantization_tables(q)
        assert all(1 <= b <= a <= 255 for a, b in zip(previous, current))
        previous = current
    for args in [(0, 8, 90), (8, 65536, 90), (8, 8, 0), (8, 8, 101), (8, 8, 90.5), (True, 8, 90)]:
        with pytest.raises(ValueError):
            build_jpeg_tables(*args)
    with pytest.raises(ValueError, match='uint32'):
        build_jpeg_tables(65535, 65535)


def _reference_segment(blocks, tables):
    """Independent string bitstream reference for decoder interoperability fixtures."""
    bits = ''

    def symbol(table, value):
        packed = tables.huffman_words[table * 256 + value]
        size = packed >> 16
        assert size
        return format(packed & 65535, f'0{size}b')

    def amplitude(value):
        size = abs(value).bit_length()
        encoded = value if value >= 0 else (1 << size) - 1 + value
        return size, format(encoded, f'0{size}b') if size else ''

    for c, block in enumerate(blocks):
        dc = 0 if c == 0 else 2
        size, value = amplitude(block[0])
        bits += symbol(dc, size) + value
        run = 0
        for k in ZIGZAG[1:]:
            if block[k] == 0:
                run += 1
                continue
            while run >= 16:
                bits += symbol(dc + 1, 240)
                run -= 16
            size, value = amplitude(block[k])
            bits += symbol(dc + 1, run * 16 + size) + value
            run = 0
        if run:
            bits += symbol(dc + 1, 0)
    bits += '1' * (-len(bits) % 8)
    raw = bytes(int(bits[i:i + 8], 2) for i in range(0, len(bits), 8))
    return raw.replace(b'\xff', b'\xff\x00')


@pytest.mark.parametrize('quality', [1, 50, 90, 100])
def test_reference_bitstream_decodes_odd_dimensions_and_restarts(quality):
    image_module = pytest.importorskip('PIL.Image')
    tables = build_jpeg_tables(19, 9, quality)
    block = [0] * 64
    block[0] = -12  # Negative DC amplitude; reset at every MCU.
    block[ZIGZAG[34]] = -2  # Two ZRL codes followed by negative AC and EOB.
    segment = _reference_segment([block, [0] * 64, [0] * 64], tables)
    payload = bytearray(tables.header)
    for i in range(tables.mcu_count):
        payload += segment
        if i + 1 < tables.mcu_count:
            payload += bytes((255, 208 + i % 8))
    payload += b'\xff\xd9'
    with image_module.open(io.BytesIO(payload)) as image:
        image.load()
        assert image.size == (19, 9)
        assert image.mode == 'RGB'
        # Restarting predictors makes each full MCU identical.
        assert image.crop((0, 0, 8, 8)).tobytes() == image.crop((8, 0, 16, 8)).tobytes()


def test_segment_bound_includes_worst_codes_stuffing_padding_and_restart():
    words = huffman_table_words()
    # Three blocks, DC <=11 bits, AC <=10 bits, worst Huffman length <=16.
    max_dc = max(words[t * 256 + s] >> 16 for t in (0, 2) for s in range(12))
    max_ac = max(words[t * 256 + s] >> 16 for t in (1, 3) for s in range(256))
    bits = 3 * (max_dc + 11 + 63 * (max_ac + 10))
    assert 2 * ((bits + 7) // 8) + 2 <= SEGMENT_BYTES
