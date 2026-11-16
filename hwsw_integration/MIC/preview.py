"""OLED frames for MIC recording, drawn exactly like 0_RUN (emoji + direction arrow, 16 px caption).

OLED1 = 0_RUN's emoji screen: neutral face, arrow in the left/right margin only for LEFT/RIGHT.
OLED2 = caption with 0_RUN's fixed 16 px font. PNGs are saved 512x256 like 0_RUN/output.
"""
from __future__ import annotations

import functools
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "CPU", ROOT / "STT", ROOT / "SER" / "SenseVoiceSmall"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import oled_common  # noqa: E402
import ser_oled1  # noqa: E402
from pc.protocol import bitunpack_ssd1306  # noqa: E402

CAPTION_SIZE = 16  # 0_RUN default --font-size


@functools.lru_cache(maxsize=64)
def caption(text: str) -> bytes:
    """Same layout as 0_RUN/stt_ser_oled.py fixed_size_renderer(16)."""
    font, step = oled_common.font(CAPTION_SIZE), int(CAPTION_SIZE * 1.2)
    max_w = oled_common.WIDTH - 2 * oled_common.MARGIN
    max_h = oled_common.HEIGHT - 2 * oled_common.MARGIN
    im = oled_common.Image.new("1", (oled_common.WIDTH, oled_common.HEIGHT), 0)
    draw = oled_common.ImageDraw.Draw(im)
    lines = oled_common._wrap(draw, text, font, max_w)[-max(1, max_h // step):]
    y = oled_common.MARGIN + (max_h - len(lines) * step) // 2
    for line in lines:
        draw.text((oled_common.MARGIN, y), line, font=font, fill=1)
        y += step
    return oled_common.bitpack_ssd1306(im)


def direction(prediction: str) -> bytes:
    return ser_oled1.render_emoji("neutral", prediction)


_last_saved: dict[Path, bytes] = {}
_warned = False


def save(directory, oled1_frame: bytes, oled2_frame: bytes) -> bool:
    """oled1_latest.png / oled2_latest.png, 512x256, atomic replace for open viewers.

    A preview must never stop a recording: an image viewer that is reading the PNG at that moment
    makes Windows refuse the replace (WinError 5), so retry briefly, then skip this frame and warn
    once. Unchanged frames are not rewritten, which also keeps such collisions rare."""
    global _warned
    directory = Path(directory)
    ok = True
    for name, frame in (("oled1_latest.png", oled1_frame), ("oled2_latest.png", oled2_frame)):
        target = directory / name
        if _last_saved.get(target) == frame:
            continue
        temporary = directory / f".{name}.tmp.png"
        try:
            directory.mkdir(parents=True, exist_ok=True)
            bitunpack_ssd1306(frame).resize((512, 256), resample=0).save(temporary)
            for attempt in range(3):
                try:
                    os.replace(temporary, target)
                    _last_saved[target] = frame
                    break
                except PermissionError:
                    if attempt == 2:
                        raise
                    time.sleep(0.02)
        except OSError as exc:
            ok = False
            if not _warned:
                _warned = True
                print(f"[preview] could not update {target.name} ({exc.__class__.__name__}); the viewer may "
                      "be holding it. Recording continues; later frames retry.", file=sys.stderr, flush=True)
    return ok
