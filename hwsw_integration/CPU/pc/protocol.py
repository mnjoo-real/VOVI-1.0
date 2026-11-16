"""VoVi TCP wire format v1; byte order is little-endian for every integer.

The framing is deliberately simple, ESP-IDF needs no third-party WebSocket component.
Use only on trusted LANs (token is NOT encrypted; do not forward this port).
"""
from __future__ import annotations
from dataclasses import dataclass
import struct

MAGIC = b"VOV1"
AUTH = struct.Struct("<4s32s")  # Device -> PC once; PC replies OKAY or NOPE.
AUDIO = struct.Struct("<4sBBHIQ")  # magic, kind=0 (PCM) or 2 (energy), group (0/1), samples, seq, first_index
KIND_PCM, KIND_ENERGY = 0, 2
# Energy stream: the PC answers OKEN instead of OKAY and each packet's payload is 2 x float32, the mean
# square of the 150 Hz high-passed, normalized signal of the group's two channels over `samples` frames.
ENERGY = struct.Struct("<2f")
REPLY_PCM, REPLY_ENERGY = b"OKAY", b"OKEN"
DISPLAY = struct.Struct("<4sBBIH")  # magic, kind=1, OLED id (0/1), revision, byte count
WIDTH, HEIGHT = 128, 64
FRAME_BYTES = WIDTH * HEIGHT // 8
AUDIO_SAMPLES = 256
SAMPLE_RATE = 16000

@dataclass(frozen=True)
class AudioPacket:
    group: int
    seq: int
    first: int
    samples: int
    stereo: bytes


def decode_audio(header: bytes, payload: bytes) -> AudioPacket:
    if len(header) != AUDIO.size:
        raise ValueError("invalid audio header size")
    magic, kind, group, samples, seq, first = AUDIO.unpack(header)
    if magic != MAGIC or kind != 0 or group not in (0, 1):
        raise ValueError("invalid audio magic/kind/group")
    if not (1 <= samples <= AUDIO_SAMPLES) or len(payload) != samples * 4:
        raise ValueError("invalid audio payload size")
    return AudioPacket(group, seq, first, samples, payload)


def payload_size(kind: int, samples: int) -> int:
    """Bytes that follow an AUDIO header of this kind."""
    if kind == KIND_PCM:
        return samples * 4
    if kind == KIND_ENERGY:
        return ENERGY.size
    raise ValueError(f"unknown audio kind {kind}")


def encode_energy(group: int, sequence: int, first: int, samples: int, mean_squares) -> bytes:
    """Test/simulator energy packet."""
    return AUDIO.pack(MAGIC, KIND_ENERGY, group, samples, sequence & 0xFFFFFFFF, first) + ENERGY.pack(*mean_squares)


def encode_display(screen: int, revision: int, bitmap: bytes) -> bytes:
    if screen not in (0, 1) or len(bitmap) != FRAME_BYTES:
        raise ValueError("invalid OLED id or bitmap size")
    return DISPLAY.pack(MAGIC, 1, screen, revision & 0xFFFFFFFF, len(bitmap)) + bitmap


def bitpack_ssd1306(image) -> bytes:
    """Convert 128x64 Pillow image to SSD1306 page addressing (128 bytes/page)."""
    if image.size != (WIDTH, HEIGHT):
        raise ValueError("wrong image resolution")
    img = image.convert("1")
    p = img.load()
    result = bytearray()
    for page in range(HEIGHT // 8):
        for x in range(WIDTH):
            value = 0
            for bit in range(8):
                if p[x, page * 8 + bit]:
                    value |= 1 << bit
            result.append(value)
    return bytes(result)


def bitunpack_ssd1306(data: bytes):
    from PIL import Image
    if len(data) != FRAME_BYTES:
        raise ValueError("invalid bitmap")
    img = Image.new("1", (WIDTH, HEIGHT), 0)
    px = img.load()
    for page in range(8):
        for x in range(WIDTH):
            value = data[page * 128 + x]
            for bit in range(8):
                px[x, page * 8 + bit] = 255 if value & (1 << bit) else 0
    return img


def encode_audio(group: int, sequence: int, first: int, stereo) -> bytes:
    """Test/simulator device packet from a [samples,2] int16 numpy array."""
    import numpy as np
    arr = np.asarray(stereo)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.dtype != np.int16:
        raise ValueError("audio payload needs shape [N,2], dtype int16")
    if group not in (0, 1) or not 1 <= len(arr) <= AUDIO_SAMPLES:
        raise ValueError("invalid channel group or samples")
    if first < 0 or sequence < 0:
        raise ValueError("negative sample index or sequence")
    return (AUDIO.pack(MAGIC, 0, group, len(arr), sequence & 0xFFFFFFFF, first)
            + arr.astype('<i2', copy=False).tobytes())
