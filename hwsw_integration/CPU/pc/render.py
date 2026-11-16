"""Two 1-bit OLED screens. All Korean glyphs are rasterized on the PC."""
from __future__ import annotations
from functools import lru_cache
import os
import re
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from .protocol import WIDTH, HEIGHT, bitpack_ssd1306

BOLD_FONT_FILES = [
    r"C:\Windows\Fonts\malgunbd.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
]

FONT_FILES = [
    r"C:\Windows\Fonts\malgun.ttf", r"C:\Windows\Fonts\malgunbd.ttf",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
]

@lru_cache(maxsize=16)
def font(size=13, strong=False):
    preferred = os.environ.get("VOVI_FONT_BOLD" if strong else "VOVI_FONT", "")
    paths = ([preferred] if preferred else []) + (BOLD_FONT_FILES if strong else []) + FONT_FILES
    for file in paths:
        if file and Path(file).exists():
            return ImageFont.truetype(file, size=size)
    raise RuntimeError("Korean font missing; set VOVI_FONT to a Korean .ttf/.ttc file")


def _width(draw, content: str, f):
    return draw.textbbox((0, 0), content, font=f)[2]


def _words(text):
    # Keep canonical characters. Whitespace separates display words only.
    return re.findall(r"\S+|\s+", text)


def render_caption(text: str, style_tokens: list[dict] | None = None, final: bool = True) -> bytes:
    """Display selected visible page; text remains unchanged in the upstream transcript.

    style_tokens is optional: [{"text":"...", "emphasis":bool, "extension":bool,
                                "pause":bool, "weight": 400|700}].
    Word/character style is deliberately only an OLED approximation, not
    the original Ahn color or four calibrated font weights.
    """
    im = Image.new("1", (WIDTH, HEIGHT), 0)
    d = ImageDraw.Draw(im)
    small = font(9)
    d.text((2, 0), "VoVi", font=small, fill=1)
    d.text((93, 0), "FINAL" if final else "LIVE", font=small, fill=1)
    d.line((1, 11, 126, 11), fill=1)

    if style_tokens is None:
        pieces = [(token, False) for token in _words(text)]
    else:
        pieces = []
        for t in style_tokens:
            s = str(t.get("text", ""))
            if t.get("extension"):
                s += "~"
            if t.get("emphasis"):
                s += "!"
            if t.get("pause"):
                s += "…"
            pieces += [(tok, bool(t.get("emphasis") or t.get("weight", 400) >= 700)) for tok in _words(s)]
    # Work in pixel widths, not number of Korean characters.
    lines = [[]]
    widths = [0]
    max_w = 124
    for piece, strong in pieces:
        f = font(12, strong)
        # Break overlong words into glyph units so they still fit on the OLED.
        chunks = [piece] if _width(d, piece, f) <= max_w else list(piece)
        for part in chunks:
            if not lines[-1] and part.isspace():
                continue
            w = _width(d, part, f)
            if widths[-1] + w > max_w and lines[-1]:
                lines.append([])
                widths.append(0)
                if part.isspace():
                    continue
            lines[-1].append((part, strong))
            widths[-1] += w
    # Last 3 rows; earlier text is retained by the upstream canonical transcript.
    for line_num, line in enumerate(lines[-3:]):
        xpos, ypos = 2, 14 + 16 * line_num
        for chunk, strong in line:
            d.text((xpos, ypos), chunk, font=font(12, strong), fill=1)
            xpos += _width(d, chunk, font(12, strong))
    return bitpack_ssd1306(im)


def _face(d, emotion: str):
    # Original monochrome vector icons, not the survey-selected colored Twemoji.
    cx, cy, radius = 94, 33, 22
    d.ellipse((cx-radius, cy-radius, cx+radius, cy+radius), outline=1, width=2)
    e = emotion.lower()
    if e == "angry":
        d.line((80, 24, 89, 29), fill=1, width=2)
        d.line((99, 29, 108, 24), fill=1, width=2)
    elif e == "sadness":
        d.arc((80, 22, 90, 30), 0, 180, fill=1, width=2)
        d.arc((99, 22, 109, 30), 0, 180, fill=1, width=2)
    else:
        d.ellipse((83, 27, 87, 31), fill=1)
        d.ellipse((101, 27, 105, 31), fill=1)
    if e == "happiness":
        d.arc((82, 31, 106, 49), 0, 180, fill=1, width=2)
    elif e == "sadness":
        d.arc((84, 40, 104, 51), 180, 360, fill=1, width=2)
    elif e == "angry":
        d.line((85, 47, 94, 42), fill=1, width=2)
        d.line((94, 42, 103, 47), fill=1, width=2)
    elif e in ("surprise", "fear"):
        d.ellipse((90, 38, 98, 50 if e == "surprise" else 47), outline=1, width=2)
        if e == "fear":
            d.line((77, 20, 87, 22), fill=1, width=2)
            d.line((101, 22, 111, 20), fill=1, width=2)
    elif e == "disgust":
        d.line((84, 44, 91, 41, 98, 46, 105, 43), fill=1, width=2)
    else:
        d.line((84, 44, 104, 44), fill=1, width=2)


def render_emotion_direction(emotion: str = "neutral", direction: str = "CENTER",
                             db: float | None = None) -> bytes:
    im = Image.new("1", (WIDTH, HEIGHT), 0)
    d = ImageDraw.Draw(im)
    # LEFT/RIGHT are wearer-relative; do not swap arrows or mirror text here.
    direct = direction.upper()
    if direct == "LEFT":
        d.line((43, 31, 8, 31), fill=1, width=4)
        d.polygon([(8, 31), (24, 18), (24, 44)], fill=1)
    elif direct == "RIGHT":
        d.line((7, 31, 42, 31), fill=1, width=4)
        d.polygon([(42, 31), (25, 18), (25, 44)], fill=1)
    elif direct == "CENTER":
        d.line((25, 50, 25, 16), fill=1, width=3)
        d.polygon([(25, 12), (15, 25), (35, 25)], fill=1)
    else:
        d.text((10, 25), "?", font=font(23), fill=1)
    _face(d, emotion)
    d.text((3, 52), direct[:6], font=font(8), fill=1)
    d.text((67, 52), emotion.upper()[:10], font=font(8), fill=1)
    return bitpack_ssd1306(im)
