"""Ahn speech style for the remote-d0 captions: `~` (stretched), `!` (emphasis), `…` (pause).

The Colab server returns the transcript with per-word start/end times; the utterance audio is
already on this machine, so the rules in Ahn/ (pitch, RMS, duration, gaps) run locally. Style
comes only from acoustics, never from the emotion result. The 1-bit OLED shows the marker
characters only; colors/weights are computed but cannot be displayed (see Ahn/README.md).
"""
from __future__ import annotations

import logging
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from Ahn import live_spans  # noqa: E402
sys.path.insert(0, str(ROOT / "STT"))
import ahn_live  # noqa: E402

LOG = logging.getLogger("vovi.style")
SAMPLE_RATE = 16000


def words_from_whisper(chunks, duration: float) -> list[dict]:
    """Server words [{text, start, end}] -> Ahn `words` (utterance-local seconds).

    Whisper times are per word, not per syllable, so no word claims syllable alignment
    (`units=[]` -> every word is styled as `word_fallback`). Times are clipped to the audio and
    made monotonic; a missing end (the last word) becomes the audio end. Words without a start
    time are dropped.
    """
    words, previous_end = [], 0.0
    for chunk in chunks:
        text = (chunk.get("text") or "").strip()
        start, end = chunk.get("start"), chunk.get("end")
        if not text or start is None:
            continue
        start = max(float(start), previous_end)
        end = min(duration if end is None else float(end), duration)
        if end <= start:
            continue
        words.append(dict(text=text, start=start, end=end, units=[]))
        previous_end = end
    return words


class SpeechStyler:
    """One per session: the Ahn statistics (history, gap clock) belong to one main speaker."""

    def __init__(self, args=None):
        self.args = args
        self.styler = ahn_live.make_styler(args)

    def style(self, text: str, chunks, samples, origin: float) -> tuple[str, dict | None]:
        """-> (caption with ~ ! … markers, stats). `origin` = utterance start on the session clock (s).
        Falls back to the plain `text` when the server sent no usable word times."""
        words = words_from_whisper(chunks or [], len(samples) / SAMPLE_RATE)
        if not words:
            return text, None
        ahn_live.begin_utterance(self.styler, self.args)
        stats = self.styler.process_utterance(words, samples, origin=origin)
        ahn_live.finish_utterance(words, stats, self.args, LOG)
        for w in words:
            unit = w["display_units"][0]
            LOG.debug("%-8s color=%s weight=%d ext=%s emph=%s pause=%s", w["text"], unit["color"],
                      unit["font_weight"], unit["extension"], w["emphasis"], w["pause"])
        styled = re.sub(r"([.,?!]+)~", r"~\1",  # stretch marker on the syllable, not after "?"
                        "".join(span["text"] for span in live_spans(words, "ahn")))
        return styled or text, stats
