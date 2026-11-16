"""Laptop microphone -> SenseVoiceSmall emotion -> emoji frame for OLED1.

STT/stt_oled2.py의 SER 버전. 발화가 끝날 때마다 감정을 추론하고
SER/SenseVoiceSmall/output/oled1_latest.png 를 실시간으로 교체한다. (ESP32 전송은 아직 없음)

    .venv\\Scripts\\python.exe ser_oled1.py                # 노트북 마이크
    .venv\\Scripts\\python.exe ser_oled1.py --wav a.wav     # 파일 한 번 추론 후 종료
    .venv\\Scripts\\python.exe ser_oled1.py --list-mics
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import functools
import hashlib
import inspect
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "CPU"))

from pc.local_mic import LocalMicrophone, list_inputs, select_input  # noqa: E402
from pc.protocol import HEIGHT, WIDTH, bitpack_ssd1306, bitunpack_ssd1306  # noqa: E402


LOG = logging.getLogger("vovi.ser")
REPO = "FunAudioLLM/SenseVoiceSmall"
MODEL_DIR = HERE / "model"
EMOJI_FONT = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "seguiemj.ttf"
SAMPLE_RATE = 16000

TAG_TO_VOVI = {
    "HAPPY": "happiness", "SAD": "sadness", "ANGRY": "angry", "NEUTRAL": "neutral",
    "FEARFUL": "fear", "DISGUSTED": "disgust", "SURPRISED": "surprise",
}
VOVI_EMOJI = {
    "happiness": "😊", "angry": "😡", "disgust": "😤", "fear": "😱",
    "neutral": "😐", "sadness": "😔", "surprise": "😮",
}


SCALE = 4  # supersampling: shapes are found at 4x, then thinned by the downscale


FRAME_CACHE = HERE / "output" / "emoji_frames.npz"
EMOJI_SIDE = 52  # emoji height/width in px (the screen is 64 tall); leaves the left/right margins for the arrows


def _build_frame(label: str | None) -> bytes:
    """128x64 1-bit frame: emoji drawn as black-and-white outlines; blank when label is None.
    Slow (~1 s each); use render_emoji(), which reads the prebuilt frames."""
    im = Image.new("1", (WIDTH, HEIGHT), 0)
    if label is not None:
        size = 109  # Segoe UI Emoji color glyphs are only valid at this size
        f = ImageFont.truetype(str(EMOJI_FONT), size)
        big = Image.new("RGBA", (size * 2, size * 2), (0, 0, 0, 0))
        ImageDraw.Draw(big).text((size // 2, size // 4), VOVI_EMOJI[label], font=f, embedded_color=True)
        big = big.crop(big.getchannel("A").point(lambda v: 255 if v > 20 else 0).getbbox())
        side = EMOJI_SIDE * SCALE
        k = side / max(big.size)  # keep aspect ratio
        big = big.resize((round(big.width * k), round(big.height * k)), Image.LANCZOS)
        pad = 3 * SCALE  # room so the silhouette outline is not clipped
        canvas = Image.new("RGBA", (big.width + 2 * pad, big.height + 2 * pad), (0, 0, 0, 0))
        canvas.paste(big, (pad, pad))
        alpha = canvas.getchannel("A")
        shape = alpha.point(lambda v: 255 if v > 128 else 0)
        outline = ImageChops.subtract(shape.filter(ImageFilter.MaxFilter(3 * SCALE + 1)), shape)
        # features = areas whose color differs from the face's dominant color.
        # darker than the face (pupils, mouth, brows) -> solid; lighter (eye whites, teeth) -> outline only
        rgb = np.asarray(canvas.convert("RGB")).astype(float)
        inside = np.asarray(shape.filter(ImageFilter.MinFilter(SCALE + 1))) > 0
        dominant = np.median(rgb[inside], axis=0)
        diff = np.abs(rgb - dominant).sum(axis=2)
        lum = rgb @ (.299, .587, .114)
        darker = lum < dominant @ (.299, .587, .114)
        grow, shrink = ImageFilter.MaxFilter(SCALE + 1), ImageFilter.MinFilter(SCALE + 1)

        def region(mask):
            img = Image.fromarray((mask & inside).astype(np.uint8) * 255)
            return img.filter(ImageFilter.MedianFilter(SCALE + 1))  # drop speckle

        def edge_of(img):
            return ImageChops.subtract(img.filter(grow), img.filter(shrink))

        dark, light = region((diff > 120) & darker), region((diff > 120) & ~darker)
        # very thick dark regions (hair, hands, steam) become outlines so they do not turn into blobs
        k_big = 12 * SCALE + 1
        big = dark.filter(ImageFilter.MinFilter(k_big)).filter(ImageFilter.MaxFilter(k_big))
        big = ImageChops.darker(dark, big.filter(ImageFilter.MaxFilter(3 * SCALE + 1)))
        solid = ImageChops.subtract(dark, big)
        line = outline
        parts = [solid, edge_of(big), edge_of(light)]
        if label == "fear":  # hands are only slightly darker than the face: separate them with their own outline
            hands = (rgb[..., 0] > 200) & (rgb[..., 1] > 95) & (rgb[..., 1] < 150) & (rgb[..., 2] < 100)
            parts.append(edge_of(region(hands)))
        for part in parts:
            line = ImageChops.lighter(line, part)
        small = line.resize((line.width // SCALE, line.height // SCALE), Image.LANCZOS)
        mask = small.point(lambda v: 255 if v > 90 else 0).convert("1")
        im.paste(mask, ((WIDTH - mask.width) // 2, (HEIGHT - mask.height) // 2))
    return bitpack_ssd1306(im)


def _cache_key() -> str:
    """Changes whenever the drawing code, scale, emoji set or font changes -> cache rebuilds."""
    font = EMOJI_FONT.stat()
    material = (inspect.getsource(_build_frame)
                + f"{SCALE}{EMOJI_SIDE}{sorted(VOVI_EMOJI.items())}{font.st_size}{font.st_mtime_ns}")
    return hashlib.sha256(material.encode()).hexdigest()


@functools.lru_cache(maxsize=None)
def _frames() -> dict[str, bytes]:
    """All 8 frames (7 emoji + blank), loaded from disk; built and saved only on a cache miss."""
    names = [*VOVI_EMOJI, "blank"]
    key = _cache_key()
    try:
        with np.load(FRAME_CACHE) as z:
            if str(z["key"]) == key and all(n in z for n in names):
                return {n: z[n].tobytes() for n in names}
    except (OSError, ValueError, KeyError):
        pass
    LOG.info("building emoji frame cache (one time, ~10 s) -> %s", FRAME_CACHE)
    frames = {n: _build_frame(None if n == "blank" else n) for n in names}
    FRAME_CACHE.parent.mkdir(parents=True, exist_ok=True)
    tmp = FRAME_CACHE.with_name("emoji_frames.tmp.npz")
    np.savez(tmp, key=key, **{n: np.frombuffer(b, np.uint8) for n, b in frames.items()})
    os.replace(tmp, FRAME_CACHE)
    return frames


def _draw_arrow(draw: ImageDraw.ImageDraw, direction: str):
    """Solid arrow in the left or right margin, pointing the way the speech comes from.
    LEFT/RIGHT are wearer-relative (same convention as CPU/pc/direction.py)."""
    cy = HEIGHT // 2
    if direction == "LEFT":
        draw.line((18, cy, 33, cy), fill=1, width=6)
        draw.polygon([(3, cy), (20, cy - 17), (20, cy + 17)], fill=1)
    else:
        draw.line((WIDTH - 34, cy, WIDTH - 19, cy), fill=1, width=6)
        draw.polygon([(WIDTH - 4, cy), (WIDTH - 21, cy - 17), (WIDTH - 21, cy + 17)], fill=1)


@functools.lru_cache(maxsize=None)
def render_emoji(label: str | None, direction: str | None = None) -> bytes:
    """Emoji frame (None = blank). direction LEFT/RIGHT adds an arrow in that margin; anything
    else (CENTER, UNKNOWN, None) draws no arrow at all."""
    frame = _frames()["blank" if label is None else label]
    if direction not in ("LEFT", "RIGHT"):
        return frame
    im = bitunpack_ssd1306(frame)
    _draw_arrow(ImageDraw.Draw(im), direction)
    return bitpack_ssd1306(im)


def save_png(frame: bytes, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.png")
    bitunpack_ssd1306(frame).resize((512, 256), resample=0).save(tmp)
    os.replace(tmp, path)  # atomic: viewers never see a half-written file


class TolerantMicrophone(LocalMicrophone):
    """CPU's LocalMicrophone aborts on any PortAudio status. Emotion inference can briefly
    starve the audio thread, and a dropped block is harmless here (no sample-exact sync),
    so input overflow is only logged; every other status stays fatal."""

    def callback(self, indata, frames, timing, status):
        if status and status.input_overflow and not (status.input_underflow or status.priming_output):
            LOG.warning("microphone input overflow (a few ms of audio dropped)")
            status = None
        super().callback(indata, frames, timing, status)


SHERPA_SENSEVOICE_DIR = ROOT / "STT" / "SenseVoiceSmall" / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"


class SherpaSenseVoiceSER:
    """CPU emotion from the sherpa-onnx SenseVoice int8 model (the one the local STT engine uses).

    No torch/funasr needed and the model can be shared with the STT recognizer. Unlike SenseVoiceSER
    there is no neutral-penalty bias (sherpa-onnx exposes only the decoded tags, not the logits), so it
    reports the model's own decision, which leans toward NEUTRAL."""

    def __init__(self, recognizer=None, threads: int = 2):
        if recognizer is None:
            import sherpa_onnx
            model = SHERPA_SENSEVOICE_DIR / "model.int8.onnx"
            if not model.exists():
                raise FileNotFoundError(f"SenseVoice model not found: {model}")
            recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(model), tokens=str(SHERPA_SENSEVOICE_DIR / "tokens.txt"), num_threads=threads)
        self.recognizer = recognizer
        self.last_tag = ""

    def infer(self, audio) -> tuple[str, str, str]:
        """audio: 16 kHz float32 mono array -> (label, tag, raw text), same as SenseVoiceSER.infer."""
        samples = np.asarray(audio, dtype=np.float32)
        stream = self.recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, samples)
        self.recognizer.decode_stream(stream)
        result = stream.result
        self.last_tag = result.emotion.strip("<|>")  # e.g. "<|HAPPY|>" -> "HAPPY"
        return TAG_TO_VOVI.get(self.last_tag, "neutral"), self.last_tag or "(none)", result.text

    def top_probs(self, n: int = 3) -> str:
        return f"tag {self.last_tag.lower() or 'none'} (no probabilities in sherpa-onnx)"


class SenseVoiceSER:
    """SenseVoiceSmall emotion head with a tunable bias.

    The model writes its emotion as the 2nd CTC output position (after the language tag) and
    leans heavily toward NEUTRAL / EMO_UNKNOWN. We hook that position: EMO_UNKNOWN is banned and
    NEUTRAL's log-probability is lowered by `neutral_penalty` nats, so a runner-up emotion wins
    when it is within e**penalty of neutral. 0 = the model's own decision (EMO_UNKNOWN banned only).
    """
    EMO_POS = 1  # CTC output order: language, emotion, event, text-norm, text...

    def __init__(self, neutral_penalty: float = 1.5):
        from funasr import AutoModel
        from huggingface_hub import snapshot_download
        import torch
        # leave cores for the audio callback; a saturated CPU makes PortAudio report "input overflow"
        torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
        snapshot_download(REPO, local_dir=MODEL_DIR)
        self.model = AutoModel(model=str(MODEL_DIR), device="cpu", disable_update=True)
        self.neutral_penalty = neutral_penalty
        sp = self.model.kwargs["tokenizer"].sp
        self.tag_ids = {tag: sp.piece_to_id(f"<|{tag}|>") for tag in TAG_TO_VOVI}
        self.unk_id = sp.piece_to_id("<|EMO_UNKNOWN|>")
        self.probs: dict[str, float] = {}  # emotion probabilities of the last inference (after bias)
        ctc = self.model.model.ctc
        original = ctc.log_softmax

        def biased(x):
            out = original(x)
            row = out[:, self.EMO_POS, :]
            row[:, self.unk_id] = -float("inf")
            row[:, self.tag_ids["NEUTRAL"]] -= self.neutral_penalty
            ids = list(self.tag_ids.values())
            p = row[0, ids].softmax(-1)
            self.probs = {t: float(v) for t, v in zip(self.tag_ids, p)}
            return out

        ctc.log_softmax = biased

    def infer(self, audio) -> tuple[str, str, str]:
        """audio: 16 kHz float32 mono array or wav path -> (label, tag, raw)."""
        res = self.model.generate(input=audio, language="auto", use_itn=True, batch_size_s=60)
        raw = res[0]["text"]
        for tag, label in TAG_TO_VOVI.items():
            if f"<|{tag}|>" in raw:
                return label, tag, raw
        return "neutral", "(none)", raw

    def top_probs(self, n: int = 3) -> str:
        best = sorted(self.probs.items(), key=lambda kv: -kv[1])[:n]
        return " ".join(f"{t.lower()} {v:.2f}" for t, v in best)


SPEAKER_DIR = ROOT / "STT" / "speakers"
SER_MARGIN = 0.05  # an emotion must beat this speaker's neutral-reading maximum by this much
SER_FLOOR = 0.35  # ...and be at least this likely (emotions near 0 on neutral speech got thresholds ~0.1)


def build_ser_speaker(scores: list[dict[str, float]], margin: float = SER_MARGIN, floor: float = SER_FLOOR) -> dict:
    """Neutral readings -> per-emotion thresholds: the emotion's highest probability on this speaker's
    plain sentences + margin. (minjoo's neutral readings came out angry 3/10 with plain D0.)"""
    emotions = [e for e in scores[0] if e != "neutral"]
    return {"model": "d0", "margin": margin, "floor": floor, "readings": len(scores),
            "baseline_mean": {e: float(np.mean([s[e] for s in scores])) for e in scores[0]},
            "neutral_max": {e: float(max(s[e] for s in scores)) for e in emotions},
            "thresholds": {e: min(0.95, max(floor, float(max(s[e] for s in scores)) + margin)) for e in emotions}}


def load_ser_speaker(name: str) -> dict:
    path = SPEAKER_DIR / f"{name.lower()}.json"
    profile = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if "ser" not in profile:
        raise FileNotFoundError(f"no SER speaker data in {path}; run SER/ser_speaker_profile.py --name {name}")
    return profile["ser"]


def speaker_label(scores: dict[str, float], thresholds: dict[str, float]) -> str | None:
    """The emotion that clears its speaker threshold by the most; None if none does."""
    passed = {e: scores.get(e, 0.0) - t for e, t in thresholds.items() if scores.get(e, 0.0) > t}
    return max(passed, key=passed.get) if passed else None


class PersonalSER:
    """Speaker's own linear classifier on D0's 64-d emotion features (standardize -> softmax(Wx + b)).
    Trained by SER/ser_speaker_profile.py on the speaker's neutral + acted readings; stored as JSON."""

    def __init__(self, params: dict):
        self.classes = params["classes"]
        self.mean, self.scale = np.asarray(params["mean"]), np.asarray(params["scale"])
        self.coef, self.intercept = np.asarray(params["coef"]), np.asarray(params["intercept"])
        self.min_probability = float(params.get("min_probability", 0.2))
        self.min_margin = float(params.get("min_margin", 0.0))  # top-1 minus top-2; flat outputs keep the emoji

    def predict(self, features: np.ndarray) -> tuple[str | None, dict[str, float]]:
        logits = self.coef @ ((features - self.mean) / self.scale) + self.intercept
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        order = np.argsort(probs)[::-1]
        best, margin = int(order[0]), float(probs[order[0]] - probs[order[1]])
        label = self.classes[best] if probs[best] >= self.min_probability and margin >= self.min_margin else None
        return label, {c: float(p) for c, p in zip(self.classes, probs)}


class LocalD0:
    """D0_embedding on this computer's CPU (no Colab); same settings and result as RemoteD0.

    wav2vec2-large encoder + D0 head from SER/D0_embedding (weights are in the bundle). Returns a
    label only when the calibrated dev policy accepts; otherwise None (uncertain), so the emoji stays."""

    def __init__(self, calibrated: bool = True, policy: str = "dev", speaker: str | None = None):
        import torch
        torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))  # leave cores for audio + STT
        sys.path.insert(0, str(ROOT / "SER"))
        from D0_embedding import D0EmbeddingModel
        self.model = D0EmbeddingModel(device="cpu", calibrated=calibrated, policy=policy)
        self.scores: dict[str, float] = {}
        self.last_features: np.ndarray | None = None
        # D0's head is 1024 -> 64 (tanh) -> 7. Capture the 64-d emotion features in the same forward pass
        # (a hook; D0 itself is unchanged) for the speaker's personal model.
        base = getattr(self.model.engine.head, "base_head", self.model.engine.head)
        base[1].register_forward_hook(lambda module, inputs, output: setattr(
            self, "last_features", output[0].detach().cpu().numpy().astype(np.float64)))
        self.speaker = load_ser_speaker(speaker) if speaker else None
        self.personal = PersonalSER(self.speaker["personal"]) if self.speaker and self.speaker.get("personal") else None
        if self.personal:
            LOG.info("SER speaker profile %s: personal model on %d readings (leave-one-out accuracy %.2f)",
                     speaker, self.speaker["personal"]["samples"], self.speaker["personal"]["loo_accuracy"])
        elif self.speaker:
            LOG.info("SER speaker profile %s: per-emotion thresholds %s", speaker,
                     {k: round(v, 2) for k, v in self.speaker["thresholds"].items()})

    def analyze(self, audio) -> tuple[dict, str]:
        t = time.perf_counter()
        result = self.model.analyze(np.asarray(audio, dtype=np.float32), SAMPLE_RATE)
        self.scores = result.get("scores") or {}
        info = f"CPU D0 {(time.perf_counter() - t) * 1000:.0f}ms" + (
            f", reason={result['reason']}" if result.get("reason") else "")
        if self.speaker and self.scores and result.get("status") != "unavailable":
            if self.personal and self.last_features is not None:
                label, probs = self.personal.predict(self.last_features)
                self.scores = probs  # top_probs() now shows the personal model
                info += f", personal {label or 'uncertain'} (D0 {result.get('label') or result.get('status')})"
            else:
                label = speaker_label(self.scores, self.speaker["thresholds"])
                info += f", speaker label {label or 'none'} (D0 {result.get('label') or result.get('status')})"
            result = dict(result, label=label, status="accepted" if label else "uncertain")
        return result, info

    def infer(self, audio) -> tuple[str | None, str, str]:
        result, info = self.analyze(audio)
        return result.get("label"), result.get("status", "?"), info

    def top_probs(self, n: int = 3) -> str:
        best = sorted(self.scores.items(), key=lambda kv: -kv[1])[:n]
        return " ".join(f"{t} {v:.2f}" for t, v in best) or "-"


class RemoteD0:
    """D0_embedding running on a Colab GPU (0_RUN/colab_d0_server.ipynb); same interface as SenseVoiceSER.

    Sends one utterance as raw int16 PCM over HTTPS with a bearer token. The server answers
    with the 7-emotion scores and, only when its confidence/margin policy accepts, a label.
    """

    def __init__(self, url: str, token: str, timeout: float = 15.0, transcribe: bool = False,
                 words: bool = False):
        if not url.startswith("https://"):
            raise ValueError("--url must be the https:// tunnel address printed by the Colab notebook")
        if not token:
            raise ValueError("--token (or env D0_TOKEN) is required")
        self.base, self.token, self.timeout = url.rstrip("/"), token, timeout
        self.transcribe = transcribe  # ask the server for the utterance's transcript too (same request)
        self.words = words  # ...and per-word start/end times (needed for the Ahn speech style)
        self.scores: dict[str, float] = {}
        health = self._request("GET", "/health")
        LOG.info("Colab D0 server ok: %s", health)

    def _request(self, method: str, path: str, body: bytes | None = None, rate: int = SAMPLE_RATE) -> dict:
        req = urllib.request.Request(self.base + path, data=body, method=method, headers={
            "Authorization": f"Bearer {self.token}", "X-Sample-Rate": str(rate),
            "Content-Type": "application/octet-stream", "User-Agent": "vovi-ser/1.0",
            **({"X-Transcribe": "1"} if self.transcribe and method == "POST" else {}),
            **({"X-Words": "1"} if self.words and method == "POST" else {})})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"server returned HTTP {exc.code}: {exc.read()[:200]!r}") from exc

    def infer(self, audio) -> tuple[str | None, str, str]:
        """audio: 16 kHz float32 mono array or wav path -> (label or None, status, info)."""
        result, info = self.analyze(audio)
        return result.get("label"), result.get("status", "?"), info

    def analyze(self, audio) -> tuple[dict, str]:
        """Same input as infer() -> (the server's full result, timing info).
        With transcribe=True the result also has 'text' from the same utterance."""
        rate = SAMPLE_RATE
        if isinstance(audio, (str, Path)):
            import soundfile as sf
            data, rate = sf.read(str(audio), dtype="float32", always_2d=True)
            audio = data.mean(axis=1)
        pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
        t = time.perf_counter()
        result = self._request("POST", "/analyze", pcm, rate)
        round_trip = (time.perf_counter() - t) * 1000
        self.scores = result.get("scores") or {}
        server, stt = result.get("server_ms"), result.get("stt_ms")
        info = (f"round-trip {round_trip:.0f}ms" + (f", GPU SER {server:.0f}ms" if server else "")
                + (f", STT {stt:.0f}ms" if stt else "")
                + (f", reason={result['reason']}" if result.get("reason") else ""))
        return result, info

    def top_probs(self, n: int = 3) -> str:
        best = sorted(self.scores.items(), key=lambda kv: -kv[1])[:n]
        return " ".join(f"{t} {v:.2f}" for t, v in best) or "-"


class Endpointer:
    """Energy-based utterance endpointing (same idea as WhisperBackend)."""

    def __init__(self, threshold, silence_sec, min_sec, max_sec):
        self.threshold = threshold
        self.silence = int(SAMPLE_RATE * silence_sec)
        self.min = int(SAMPLE_RATE * min_sec)
        self.max = int(SAMPLE_RATE * max_sec)
        self.preroll = np.empty(0, np.float32)
        self.buf: list[np.ndarray] = []
        self.total = self.quiet = 0
        self.speaking = False

    def feed(self, mono: np.ndarray) -> np.ndarray | None:
        above = float(np.sqrt(np.mean(mono * mono))) >= self.threshold
        self.preroll = np.concatenate((self.preroll, mono))[-3200:]
        if not self.speaking:
            if not above:
                return None
            self.speaking, self.buf = True, [self.preroll.copy()]
            self.total, self.quiet = len(self.preroll), 0
            return None
        self.buf.append(mono.copy())
        self.total += len(mono)
        self.quiet = 0 if above else self.quiet + len(mono)
        if self.quiet >= self.silence or self.total >= self.max:
            audio = np.concatenate(self.buf)
            self.speaking, self.buf, self.total = False, [], 0
            return audio if len(audio) - self.quiet >= self.min else None
        return None


class EmojiScreen:
    """The emoji on OLED1: neutral by default; a detected emotion replaces it for `hold_sec`
    and the screen then falls back to neutral. `send(frame)` is async and delivers a 128x64
    frame (PNG file, ESP32, or both)."""

    def __init__(self, send, hold_sec: float):
        self.send, self.hold_sec = send, hold_sec
        self.current = "neutral"
        self.shown_at = None  # when a non-neutral emotion went up; None while neutral is shown
        self.direction = None  # "LEFT" / "RIGHT" draw an arrow; None (also CENTER/UNKNOWN) draws nothing
        self.lock = asyncio.Lock()  # apply(), tick() and set_direction() may run from different tasks

    async def _show(self):
        await self.send(render_emoji(self.current, self.direction))

    async def start(self):
        await self._show()

    async def apply(self, label: str):
        async with self.lock:
            if label != self.current:
                self.current = label
                await self._show()
            self.shown_at = time.monotonic() if label != "neutral" else None  # same emotion again re-arms the timer

    async def tick(self):
        async with self.lock:
            if self.shown_at is not None and time.monotonic() - self.shown_at >= self.hold_sec:
                LOG.info("back to neutral")
                self.current, self.shown_at = "neutral", None
                await self._show()

    async def set_direction(self, direction: str | None):
        direction = direction if direction in ("LEFT", "RIGHT") else None
        async with self.lock:
            if direction != self.direction:
                self.direction = direction
                await self._show()


async def classify(ser, utterance: np.ndarray, screen: EmojiScreen):
    """Run one utterance through the SER backend and update the screen. Never raises."""
    t = time.perf_counter()
    try:
        label, tag, raw = await asyncio.to_thread(ser.infer, utterance)
    except Exception as exc:  # e.g. network hiccup to Colab: skip this utterance, keep running
        LOG.warning("inference failed (%s: %s); skipping utterance", type(exc).__name__, exc)
        return
    LOG.info("%s %s %.2fs [%s]  %s", VOVI_EMOJI.get(label, "·"), label or tag,
             time.perf_counter() - t, ser.top_probs(), raw)
    if label is not None:  # None = uncertain / unavailable: keep whatever is on screen
        await screen.apply(label)


async def live(args, ser):
    audio_queue: asyncio.Queue = asyncio.Queue(maxsize=50)
    mic_task = asyncio.create_task(TolerantMicrophone(args.mic_config).run(audio_queue, args.chunk))
    end = Endpointer(args.vad_rms, args.silence_sec, args.min_sec, args.max_sec)
    screen = EmojiScreen(lambda frame: asyncio.to_thread(save_png, frame, args.png), args.hold_sec)
    await screen.start()
    LOG.info("listening... latest frame -> %s", args.png)
    try:
        while True:
            try:
                mono = await asyncio.wait_for(audio_queue.get(), timeout=.5)
            except asyncio.TimeoutError:
                mono = None
            if mic_task.done():
                mic_task.result()
                raise RuntimeError("microphone task stopped unexpectedly")
            if mono is not None and (utt := end.feed(mono)) is not None:
                await classify(ser, utt, screen)
            else:
                await screen.tick()
    finally:
        mic_task.cancel()
        await asyncio.gather(mic_task, return_exceptions=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wav", help="infer one file, write the PNG, exit")
    p.add_argument("--list-mics", action="store_true")
    p.add_argument("--mic-device", type=lambda v: int(v) if v.isdecimal() else v)
    p.add_argument("--mic-samplerate", type=int)
    p.add_argument("--vad-rms", type=float, default=0.012)
    p.add_argument("--silence-sec", type=float, default=0.6)
    p.add_argument("--min-sec", type=float, default=0.5, help="ignore shorter utterances")
    p.add_argument("--max-sec", type=float, default=8.0)
    p.add_argument("--chunk", type=int, default=8000)
    p.add_argument("--backend", choices=["sensevoice", "d0-remote"], default="sensevoice",
                   help="sensevoice = local SenseVoiceSmall; d0-remote = D0_embedding on a Colab GPU")
    p.add_argument("--url", help="d0-remote: https tunnel address printed by 0_RUN/colab_d0_server.ipynb")
    p.add_argument("--token", default=os.environ.get("D0_TOKEN", ""), help="d0-remote: bearer token (or env D0_TOKEN)")
    p.add_argument("--timeout", type=float, default=15.0, help="d0-remote: seconds to wait per request")
    p.add_argument("--neutral-penalty", type=float, default=1.5,
                   help="sensitivity: nats subtracted from NEUTRAL (0 = model default, higher = reacts to weaker emotion)")
    p.add_argument("--hold-sec", type=float, default=5.0, help="a non-neutral emoji stays this long, then back to neutral")
    p.add_argument("--png", type=Path, default=HERE / "output" / "oled1_latest.png")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    if args.list_mics:
        list_inputs()
        sys.exit()
    _frames()  # load (or build once) the emoji frames before anything is on the clock
    if args.backend == "d0-remote":
        ser = RemoteD0(args.url or "", args.token, args.timeout)
    else:
        ser = SenseVoiceSER(args.neutral_penalty)
    if args.wav:
        label, tag, raw = ser.infer(args.wav)
        if label is not None:
            save_png(render_emoji(label), args.png)
        print(VOVI_EMOJI.get(label, "·"), label or tag, f"[{ser.top_probs()}]", raw, "->", args.png)
        sys.exit()
    args.mic_config = select_input(args.mic_device, args.mic_samplerate)
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(live(args, ser))
