"""sherpa-onnx backends for the OLED STT tests. Both expose `async on_audio(mono)`,
where `mono` is 16 kHz float32 in [-1, 1], and return a list of `Caption`."""
from __future__ import annotations

import asyncio
import logging

import numpy as np

from oled_common import Caption

LOG = logging.getLogger("vovi.stt")
SAMPLE_RATE = 16000


class StreamingBackend:
    """True streaming recognizer (zipformer transducer): partial text on every chunk,
    final text when the sherpa-onnx endpoint detector fires."""

    def __init__(self, recognizer):
        self.recognizer = recognizer
        self.stream = recognizer.create_stream()
        self.last = ""

    def _process(self, mono: np.ndarray) -> list[Caption]:
        r = self.recognizer
        self.stream.accept_waveform(SAMPLE_RATE, mono)
        while r.is_ready(self.stream):
            r.decode_stream(self.stream)
        text = r.get_result(self.stream)
        text = getattr(text, "text", text).strip()
        events = []
        if r.is_endpoint(self.stream):
            if text:
                events.append(Caption(text, final=True))
            r.reset(self.stream)
            self.last = ""
        elif text and text != self.last:
            self.last = text
            events.append(Caption(text, final=False))
        return events

    async def on_audio(self, mono: np.ndarray) -> list[Caption]:
        return await asyncio.to_thread(self._process, mono) if len(mono) else []


class UtteranceBackend:
    """Wraps a non-streaming recognizer (SenseVoice): RMS endpointing, a refreshed
    partial every `partial_sec` while speaking, final after `silence_sec` of quiet.

    Inference runs in a worker thread so audio keeps being consumed; a partial is
    skipped if the previous one is still running."""

    def __init__(self, recognize, vad_rms=0.012, silence_sec=0.6, max_sec=8.0, partial_sec=1.0):
        self.recognize = recognize  # float32 samples -> text
        self.vad_rms = vad_rms
        self.silence_frames = int(SAMPLE_RATE * silence_sec)
        self.max_frames = int(SAMPLE_RATE * max_sec)
        self.partial_frames = int(SAMPLE_RATE * partial_sec)
        self.preroll = np.empty(0, np.float32)
        self.buf: list[np.ndarray] = []
        self.total = self.silent = self.partial_at = 0
        self.speaking = False
        self.lock = asyncio.Lock()
        self.pending: asyncio.Task | None = None
        self.emit: asyncio.Queue[Caption] = asyncio.Queue(maxsize=8)

    async def _submit(self, samples: np.ndarray, final: bool):
        async with self.lock:
            try:
                text = (await asyncio.to_thread(self.recognize, samples)).strip()
            except Exception:
                LOG.exception("recognition failed")
                return
            if not text:
                return
            if self.emit.full():
                self.emit.get_nowait()
            self.emit.put_nowait(Caption(text, final=final))

    def _drain(self) -> list[Caption]:
        out = []
        while not self.emit.empty():
            out.append(self.emit.get_nowait())
        return out

    async def on_audio(self, mono: np.ndarray) -> list[Caption]:
        if not len(mono):
            return self._drain()
        above = float(np.sqrt(np.mean(mono * mono))) >= self.vad_rms
        self.preroll = np.concatenate((self.preroll, mono))[-3200:]
        if not self.speaking:
            if not above:
                return self._drain()
            self.speaking = True
            self.buf, self.total = [self.preroll.copy()], len(self.preroll)
            self.silent = self.partial_at = 0
        else:
            self.buf.append(mono.copy())
            self.total += len(mono)
            self.silent = 0 if above else self.silent + len(mono)

        if self.silent >= self.silence_frames or self.total >= self.max_frames:
            samples = np.concatenate(self.buf)
            self.speaking, self.buf, self.total = False, [], 0
            asyncio.create_task(self._submit(samples, final=True))
        elif self.total - self.partial_at >= self.partial_frames:
            if self.pending is None or self.pending.done():
                self.partial_at = self.total
                self.pending = asyncio.create_task(self._submit(np.concatenate(self.buf), final=False))
        return self._drain()
