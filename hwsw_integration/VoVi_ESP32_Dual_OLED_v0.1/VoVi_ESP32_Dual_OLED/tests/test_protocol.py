import struct
import numpy as np
import pytest
from PIL import Image
from pc.protocol import (AUDIO, AUDIO_SAMPLES, AUTH, DISPLAY, FRAME_BYTES,
                         MAGIC, bitpack_ssd1306, bitunpack_ssd1306,
                         decode_audio, encode_audio, encode_display)


def test_wire_sizes():
    assert AUDIO.size == 20
    assert DISPLAY.size == 12
    assert AUTH.size == 36
    assert FRAME_BYTES == 1024


def test_pcm_packet_roundtrip():
    pcm = np.arange(512, dtype=np.int16).reshape(256, 2)
    data = encode_audio(1, 42, 4096, pcm)
    packet = decode_audio(data[:20], data[20:])
    assert packet.group == 1 and packet.seq == 42 and packet.first == 4096
    np.testing.assert_array_equal(np.frombuffer(packet.stereo, dtype='<i2').reshape(-1, 2), pcm)


def test_corrupt_packet_rejected():
    pcm = np.zeros((256, 2), np.int16)
    raw = encode_audio(0, 0, 0, pcm)
    with pytest.raises(ValueError):
        decode_audio(raw[:20], raw[20:-1])
    with pytest.raises(ValueError):
        decode_audio(b'FAIL' + raw[4:20], raw[20:])
    with pytest.raises(ValueError):
        encode_display(2, 1, bytes(FRAME_BYTES))


def test_page_bitmap_roundtrip():
    im = Image.new('1', (128, 64), 0)
    for x in range(128):
        for y in range(64):
            if (x + y) % 11 == 0:
                im.putpixel((x, y), 255)
    assert list(bitunpack_ssd1306(bitpack_ssd1306(im)).getdata()) == list(im.getdata())
