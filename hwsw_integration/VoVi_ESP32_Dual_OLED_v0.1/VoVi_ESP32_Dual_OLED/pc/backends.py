"""Caption backends for proof-of-transport, Whisper and pre-existing VoVi LiveSession.

No claim is made that whisper word-RMS heuristic is the Ahn et al. algorithm.
Use --backend adapter to wire the project's EXISTING actual STT/style/SER pipeline.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
import asyncio
import importlib
import logging
import numpy as np

LOG = logging.getLogger(__name__)

@dataclass
class Caption:
    text: str
    final: bool = True
    emotion: str = "neutral"
    style_tokens: list[dict] | None = None


class DemoBackend:
    """Synthetic on-screen test; NOT audio recognition."""
    def __init__(self):
        self.frames = 0
        self.index = 0

    async def on_audio(self, mono: np.ndarray, final: bool = False) -> list[Caption]:
        self.frames += len(mono)
        if self.frames >= 16000 * 4:
            self.frames = 0
            text = ["오늘 회의를 시작하겠습니다!", "이번 발표는 정말 중요합니다!", "그런데 좋은 소식이 있습니다."][self.index % 3]
            self.index += 1
            return [Caption(text, True, ["happiness", "neutral", "surprise"][self.index % 3],
                            [{"text": text, "weight": 700}])]
        return []

    async def finish(self) -> list[Caption]:
        return []


class ExternalBackend:
    """Adapter factory: `module:function` returns object exposing .feed(mono, sequence, final=False).
    The returned object may implement optional .finish(). Events must be normalized.
    We do not presume LiveSession constructor or its return format without source.
    """
    def __init__(self, factory_path: str):
        name, sep, fn = factory_path.partition(":")
        if not sep:
            raise ValueError("--adapter needs module:function")
        self.session = getattr(importlib.import_module(name), fn)()
        self.sequence = 0

    @staticmethod
    def _parse(result: Any) -> list[Caption]:
        if result is None:
            return []
        if isinstance(result, Caption):
            return [result]
        if isinstance(result, dict):
            result = [result]
        elif not isinstance(result, (list, tuple)):
            raise TypeError("adapter must return dict, list[dict], Caption, or None")
        out = []
        for r in result:
            if isinstance(r, Caption):
                out.append(r)
            elif isinstance(r, dict):
                if "text" not in r:
                    raise ValueError("adapter event missing canonical 'text'")
                out.append(Caption(text=str(r["text"]), final=bool(r.get("final", True)),
                                   emotion=str(r.get("emotion", "neutral")),
                                   style_tokens=r.get("style_tokens")))
            else:
                raise TypeError("unrecognized adapter event")
        return out

    async def on_audio(self, mono: np.ndarray, final: bool = False) -> list[Caption]:
        seq = self.sequence
        self.sequence += 1
        ret = await asyncio.to_thread(self.session.feed, mono, seq, final=final)
        return self._parse(ret)

    async def finish(self) -> list[Caption]:
        method = getattr(self.session, "finish", None)
        if method is not None:
            return self._parse(await asyncio.to_thread(method))
        # Explicit flush requested by documented LiveSession.feed API.
        return await self.on_audio(np.empty(0, dtype=np.float32), final=True)


class WhisperBackend:
    """Optional actual Korean STT: utterance endpointing + partial refresh.

    CPU/GPU inference runs in a worker, never on the device/network I/O thread.
    Emotion stays neutral until a real SER adapter is supplied.
    Style is a word-level energy HEURISTIC, not the poster's syllable-aligned pipeline.
    """
    def __init__(self, model: str = "large-v3-turbo", device: str = "auto", compute_type: str = "default",
                 threshold: float = 0.012, silence_sec: float = 0.6, max_sec: float = 8.0,
                 model_instance=None):
        if model_instance is None:
            from faster_whisper import WhisperModel
            self.model = WhisperModel(model, device=device, compute_type=compute_type)
        else:
            self.model = model_instance
        self.threshold = threshold
        self.silence_frames = int(16000 * silence_sec)
        self.max_frames = int(16000 * max_sec)
        self.preroll = np.empty(0, np.float32)
        self.buf: list[np.ndarray] = []
        self.total = 0
        self.silent = 0
        self.speaking = False
        self.partial_step = 0
        self.lock = asyncio.Lock()
        self.pending: asyncio.Task | None = None
        self.emit: asyncio.Queue[Caption] = asyncio.Queue(maxsize=8)
        self._closed = False

    def _recognize(self, samples: np.ndarray, final: bool) -> Caption | None:
        segments, _ = self.model.transcribe(samples, language="ko", beam_size=3,
                                            word_timestamps=final, vad_filter=False,
                                            condition_on_previous_text=False)
        result = list(segments)
        text = "".join(s.text for s in result).strip()
        if not text:
            return None
        styles = None
        if final:
            words = [w for seg in result for w in (seg.words or [])]
            if words:
                # Explicit provisional approximation, not Ahn's syllable mapping.
                energies = []
                for w in words:
                    a = max(0, int(w.start * 16000))
                    b = min(len(samples), max(a + 1, int(w.end * 16000)))
                    part = samples[a:b]
                    energies.append(float(np.sqrt(np.mean(part * part))) if len(part) else 0)
                median = max(float(np.median(energies)), 1e-4)
                styles = [{"text": w.word, "weight": (700 if e > median * 1.8 else 400),
                           "emphasis": e > median * 2.2}
                          for w, e in zip(words, energies)]
        return Caption(text=text, final=final, style_tokens=styles)

    async def _submit(self, samples: np.ndarray, final: bool):
        async with self.lock:
            try:
                result = await asyncio.to_thread(self._recognize, samples, final)
                if result:
                    # Drop outdated partial when a final is already pending.
                    if self.emit.full():
                        LOG.warning("caption updates coalesced due to slow renderer")
                        try:
                            self.emit.get_nowait()
                        except asyncio.QueueEmpty:
                            pass
                    self.emit.put_nowait(result)
            except Exception:
                LOG.exception("Whisper inference failed")

    async def on_audio(self, mono: np.ndarray, final: bool = False) -> list[Caption]:
        if not len(mono):
            return self.drain()
        rms = float(np.sqrt(np.mean(mono * mono)))
        above = rms >= self.threshold
        self.preroll = np.concatenate((self.preroll, mono))[-3200:]
        if not self.speaking:
            if not above:
                return self.drain()
            self.speaking = True
            self.buf = [self.preroll.copy()]
            self.total = len(self.preroll)
            self.silent = 0
            self.partial_step = 0
        else:
            self.buf.append(mono.copy())
            self.total += len(mono)
            self.silent = 0 if above else self.silent + len(mono)

        ended = self.silent >= self.silence_frames or self.total >= self.max_frames
        if ended:
            samples = np.concatenate(self.buf)
            self.speaking, self.buf, self.total = False, [], 0
            self.partial_step = 0
            asyncio.create_task(self._submit(samples, final=True))
        elif self.total >= 2 * 16000 and self.total - self.partial_step >= 2 * 16000:
            if self.pending is None or self.pending.done():
                self.partial_step = self.total
                self.pending = asyncio.create_task(self._submit(np.concatenate(self.buf), final=False))
        return self.drain()

    def drain(self) -> list[Caption]:
        result = []
        while not self.emit.empty():
            result.append(self.emit.get_nowait())
        return result

    async def finish(self) -> list[Caption]:
        if self.speaking and self.buf:
            await self._submit(np.concatenate(self.buf), final=True)
        if self.pending is not None:
            await self.pending
        return self.drain()
