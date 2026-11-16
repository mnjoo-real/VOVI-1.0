"""Laptop microphone -> ReturnZero (RTZR) streaming STT -> transcript on OLED2.

Credentials come from STT/returnzero/.env (RTZR_CLIENT_ID, RTZR_CLIENT_SECRET); see .env.example.
Audio is sent only while someone speaks: local RMS endpointing (same as the SenseVoice engine)
opens one WebSocket session per utterance and ends it with "EOS" after the silence, so silence is
not billed. Partial results refresh the caption while speaking; finals are joined per utterance.

Run alone:  STT\\returnzero\\run.cmd            In 0_RUN:  0_RUN\\run_stt_ser.cmd --engine returnzero
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(ROOT))

import oled_common  # noqa: E402
from oled_common import Caption  # noqa: E402
from Ahn import live_spans  # noqa: E402
import ahn_live  # noqa: E402

NAME = "returnzero"
LOG = logging.getLogger("vovi.rtzr")
SAMPLE_RATE = 16000
ENV_FILE = HERE / ".env"


def load_env(path: Path = ENV_FILE) -> dict[str, str]:
    """Minimal KEY=VALUE reader (no python-dotenv needed). Real environment variables win."""
    values: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip('"').strip("'")
    for key in list(values) + ["RTZR_CLIENT_ID", "RTZR_CLIENT_SECRET", "RTZR_API_BASE"]:
        if os.environ.get(key):
            values[key] = os.environ[key]
    return values


class TokenProvider:
    """POST /v1/authenticate with the client id/secret; reuse the JWT until 5 min before it expires."""

    def __init__(self, base: str, client_id: str, client_secret: str):
        if not client_id or not client_secret or "PUT_YOUR" in client_id + client_secret:
            raise ValueError(f"set RTZR_CLIENT_ID and RTZR_CLIENT_SECRET in {ENV_FILE} (see .env.example)")
        self.base, self.client_id, self.client_secret = base.rstrip("/"), client_id, client_secret
        self.token, self.expire_at = "", 0.0

    def get(self) -> str:
        if self.token and time.time() < self.expire_at - 300:
            return self.token
        body = urllib.parse.urlencode({"client_id": self.client_id, "client_secret": self.client_secret}).encode()
        request = urllib.request.Request(f"{self.base}/v1/authenticate", data=body, method="POST",
                                         headers={"Content-Type": "application/x-www-form-urlencoded",
                                                  "Accept": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                data = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"RTZR authentication failed: HTTP {exc.code} {exc.read()[:200]!r}") from exc
        self.token = data["access_token"]
        self.expire_at = float(data.get("expire_at") or time.time() + 3600)
        return self.token


class StreamingSession:
    """One RTZR WebSocket session = one utterance. Audio chunks go in through `send`, `finish` sends EOS."""

    def __init__(self, url: str, token: str, on_text):
        self.url, self.token, self.on_text = url, token, on_text
        self.audio: asyncio.Queue[bytes | None] = asyncio.Queue()
        self.finals: list[str] = []
        self.words: list[dict] = []  # Ahn words, seconds from the first sample of this session
        self.samples: list[np.ndarray] = []  # everything sent, for the Ahn pitch/RMS measurements
        self.task = asyncio.create_task(self._run(), name="rtzr_session")

    def send(self, mono: np.ndarray):
        self.samples.append(np.asarray(mono, dtype=np.float32))
        self.audio.put_nowait((np.clip(mono, -1, 1) * 32767).astype("<i2").tobytes())

    def finish(self):
        self.audio.put_nowait(None)

    async def _run(self):
        from websockets.asyncio.client import connect
        try:
            async with connect(self.url, additional_headers={"Authorization": f"bearer {self.token}"},
                               open_timeout=10, max_size=2 ** 20) as ws:
                receiver = asyncio.create_task(self._receive(ws))
                while (chunk := await self.audio.get()) is not None:
                    await ws.send(chunk)  # audio that queued during connect goes out first
                await ws.send("EOS")
                await asyncio.wait_for(receiver, timeout=10)  # server closes after the last final
        except Exception as exc:
            LOG.warning("RTZR streaming session failed (%s: %s)", type(exc).__name__, exc)

    async def _receive(self, ws):
        async for message in ws:
            if isinstance(message, bytes):
                continue
            data = json.loads(message)
            alternatives = data.get("alternatives") or [{}]
            text = (alternatives[0].get("text") or "").strip()
            if data.get("final"):
                if text:
                    self.finals.append(text)
                    # word start_at is relative to the segment's start_at (ms; checked on a test clip)
                    segment = float(data.get("start_at") or 0)
                    for word in alternatives[0].get("words") or []:
                        start = (segment + float(word.get("start_at", 0))) / 1000
                        end = start + float(word.get("duration", 0)) / 1000
                        if (word.get("text") or "").strip() and end > start:
                            self.words.append(dict(text=word["text"].strip(), start=start, end=end, units=[]))
                self.on_text(" ".join(self.finals), False)
            elif text:
                self.on_text(" ".join(self.finals + [text]), False)


class RtzrBackend:
    """Same interface as the local engines: on_audio(mono) -> list[Caption]."""

    def __init__(self, tokens: TokenProvider, url: str, args):
        self.tokens, self.url = tokens, url
        self.vad_rms = args.vad_rms
        self.silence_frames = int(SAMPLE_RATE * args.silence_sec)
        self.max_frames = int(SAMPLE_RATE * args.max_sec)
        self.preroll = np.empty(0, np.float32)
        self.session: StreamingSession | None = None
        self.total = self.silent = 0
        self.emit: asyncio.Queue[Caption] = asyncio.Queue(maxsize=16)
        self.last_text = ""
        # Ahn speech style on final captions (0_RUN's --style; standalone default ahn). One styler per
        # session = one main speaker's statistics; warm-up is ~20 words.
        self.args = args
        self.styler = ahn_live.make_styler(args) if getattr(args, "style", "ahn") == "ahn" else None
        self.clock = 0  # samples heard so far (session clock for the Ahn gap rules)
        self.origin = 0.0

    def _push(self, text: str, final: bool):
        if not text or (text == self.last_text and not final):
            return
        self.last_text = text
        if self.emit.full():
            self.emit.get_nowait()
        self.emit.put_nowait(Caption(text, final=final))

    async def _close(self, session: StreamingSession, origin: float):
        session.finish()
        await session.task  # all finals are in once the server closed the session
        text = " ".join(session.finals)
        if text and self.styler is not None and session.words:
            try:
                text = await asyncio.to_thread(self._style, session, origin) or text
            except Exception:
                LOG.exception("Ahn style failed; showing the plain caption")
        self._push(text, True)
        self.last_text = ""

    def _style(self, session: StreamingSession, origin: float) -> str:
        samples = np.concatenate(session.samples)
        duration = len(samples) / SAMPLE_RATE
        words = [dict(w, end=min(w["end"], duration)) for w in session.words if w["start"] < duration]
        ahn_live.begin_utterance(self.styler, self.args)
        stats = self.styler.process_utterance(words, samples, origin=origin)
        if stats.get("warmup"):
            LOG.info("style warm-up %s/%s words", stats["counts"]["duration"], self.styler.config.warmup_units)
        ahn_live.finish_utterance(words, stats, self.args, LOG)
        styled = "".join(span["text"] for span in live_spans(words, "ahn"))
        return re.sub(r"([.,?!]+)~", r"~\1", styled)  # stretch marker on the syllable, not after "?"

    async def on_audio(self, mono: np.ndarray) -> list[Caption]:
        if len(mono):
            self.clock += len(mono)
            above = float(np.sqrt(np.mean(mono * mono))) >= self.vad_rms
            self.preroll = np.concatenate((self.preroll, mono))[-3200:]  # 0.2 s before the onset
            if self.session is None and above:
                token = await asyncio.to_thread(self.tokens.get)
                self.session = StreamingSession(self.url, token, self._push)
                self.session.send(self.preroll.copy())
                self.total, self.silent = len(self.preroll), 0
                self.origin = max(0.0, (self.clock - len(self.preroll)) / SAMPLE_RATE)
            elif self.session is not None:
                self.session.send(mono)
                self.total += len(mono)
                self.silent = 0 if above else self.silent + len(mono)
                if self.silent >= self.silence_frames or self.total >= self.max_frames:
                    session, self.session = self.session, None
                    asyncio.create_task(self._close(session, self.origin))
        out = []
        while not self.emit.empty():
            out.append(self.emit.get_nowait())
        return out


def add_args(p):
    p.add_argument("--vad-rms", type=float, default=0.012, help="speech start/stop RMS threshold")
    p.add_argument("--silence-sec", type=float, default=0.6, help="silence that ends an utterance (sends EOS)")
    p.add_argument("--max-sec", type=float, default=15.0, help="force an utterance end after this long")
    p.add_argument("--stt-chunk", type=int, default=1600, help="samples per mic chunk (16 kHz; 0.1 s)")
    p.add_argument("--audio-queue", type=int, default=40)
    p.add_argument("--rtzr-itn", choices=["true", "false"], default="true", help="numbers/units as digits")
    p.add_argument("--rtzr-disfluency-filter", choices=["true", "false"], default="false",
                   help="remove fillers such as 음, 어")
    ahn_live.add_args(p)


def load(args):
    env = load_env()
    base = env.get("RTZR_API_BASE", "https://openapi.vito.ai")
    tokens = TokenProvider(base, env.get("RTZR_CLIENT_ID", ""), env.get("RTZR_CLIENT_SECRET", ""))
    tokens.get()  # fail early on bad credentials
    query = urllib.parse.urlencode({"sample_rate": SAMPLE_RATE, "encoding": "LINEAR16",
                                    "use_itn": args.rtzr_itn, "use_disfluency_filter": args.rtzr_disfluency_filter,
                                    "use_profanity_filter": "false"})
    url = base.replace("https://", "wss://").replace("http://", "ws://") + f"/v1/transcribe:streaming?{query}"
    LOG.info("RTZR authenticated (%s); streaming one session per utterance", base)
    return tokens, url


def make_backend(model, args):
    tokens, url = model
    return RtzrBackend(tokens, url, args)


if __name__ == "__main__":
    oled_common.run(sys.modules[__name__])
