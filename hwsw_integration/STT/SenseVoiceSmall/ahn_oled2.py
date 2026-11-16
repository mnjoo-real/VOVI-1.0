"""Laptop microphone -> SenseVoice-Small -> Ahn speech style (~ ! …) -> OLED.

Same endpointing as stt_oled2.py. Partials show the plain text; each final utterance is
styled from pitch / RMS / duration / gaps measured on its audio. Style comes only from
acoustics, never from emotion. The 1-bit OLED shows the marker characters only; colors
and weights are computed and logged (--verbose) but cannot be displayed on this screen.
"""
from __future__ import annotations

import asyncio
import collections
import logging
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(ROOT))

import oled_common  # noqa: E402
import stt_oled2 as sensevoice  # noqa: E402
from Ahn import live_spans  # noqa: E402
import ahn_live  # noqa: E402
from Ahn.sensevoice import words_from_sensevoice  # noqa: E402
from oled_common import Caption  # noqa: E402
from sherpa_backends import SAMPLE_RATE, UtteranceBackend  # noqa: E402

NAME = "sensevoice_ahn"
LOG = logging.getLogger("vovi.ahn")
MODEL_DIR = sensevoice.MODEL_DIR


def add_args(p):
    sensevoice.add_args(p)
    ahn_live.add_args(p)

load = sensevoice.load


class AhnUtteranceBackend(UtteranceBackend):
    def __init__(self, recognizer, args):
        super().__init__(self._recognize, args.vad_rms, args.silence_sec, args.max_sec, args.partial_sec)
        self.recognizer = recognizer
        self.args = args
        self.styler = ahn_live.make_styler(args)  # one session = one speaker's statistics
        self.clock = 0  # samples consumed so far (session clock)
        self.origins = collections.deque()  # utterance starts, FIFO with final submissions

    def _recognize(self, samples):
        stream = self.recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, samples)
        self.recognizer.decode_stream(stream)
        return stream.result

    async def on_audio(self, mono):
        was_speaking = self.speaking
        self.clock += len(mono)
        buffered = self.total + len(mono)  # utterance length if this chunk ends it
        events = await super().on_audio(mono)
        if was_speaking and not self.speaking:
            # Final submissions run FIFO under the base class lock, so origins pair up in order.
            self.origins.append(max(0.0, (self.clock - buffered) / SAMPLE_RATE))
        return events

    async def _submit(self, samples, final):
        if final:
            origin = self.origins.popleft() if self.origins else 0.0
        async with self.lock:
            try:
                result = await asyncio.to_thread(self._recognize, samples)
                text = result.text.strip()
                if not text:
                    return
                if final:
                    text = await asyncio.to_thread(self._style, result, samples, origin) or text
            except Exception:
                LOG.exception("recognition/style failed")
                return
            if self.emit.full():
                self.emit.get_nowait()
            self.emit.put_nowait(Caption(text, final=final))

    def _style(self, result, samples, origin):
        duration = len(samples) / SAMPLE_RATE
        words = words_from_sensevoice(list(result.tokens), list(result.timestamps), duration)
        if not words:
            return None
        samples = np.asarray(samples, dtype=np.float32)
        ahn_live.begin_utterance(self.styler, self.args)
        stats = self.styler.process_utterance(words, samples, origin=origin)
        for w in words:
            unit = w["display_units"][0]
            LOG.debug("%-8s color=%s weight=%d ext=%s emph=%s pause=%s", w["text"], unit["color"],
                      unit["font_weight"], unit["extension"], w["emphasis"], w["pause"])
        LOG.debug("warmup=%s counts=%s", stats["warmup"], stats["counts"])
        ahn_live.finish_utterance(words, stats, self.args, LOG)
        return tidy_markers("".join(s["text"] for s in live_spans(words, "ahn")))


def tidy_markers(caption: str) -> str:
    """SenseVoice glues punctuation to the word, so Ahn's stretch marker landed after it ("거야?~").
    Put it on the spoken syllable instead ("거야~?"); Ahn itself is used unmodified."""
    return re.sub(r"([.,?!]+)~", r"~\1", caption)


def make_backend(recognizer, args):
    return AhnUtteranceBackend(recognizer, args)


if __name__ == "__main__":
    oled_common.run(sys.modules[__name__])
