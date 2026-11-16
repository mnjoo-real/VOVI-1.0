"""VoVi PC receiver, 4-channel energy direction estimator, STT adapter, OLED frame server.

Run from project root: python -m pc.server --backend demo --token ...
"""
from __future__ import annotations
import argparse
import asyncio
from collections import deque
import contextlib
import logging
import math
import os
import struct
import time
import numpy as np
from .backends import Caption, DemoBackend, ExternalBackend, WhisperBackend
from .audio_mix import WeightedMicMixer
from .direction import DIRECTION_FRAME, classify, energy_difference, group_powers
from .protocol import AUDIO, AUTH, MAGIC, AUDIO_SAMPLES, encode_display, decode_audio
from .render import render_caption, render_emotion_direction, font

LOG = logging.getLogger("vovi.server")


class DirectionEstimator:
    """0.5-second mean squared channel levels: wearer-relative MIC1+MIC2 RIGHT, MIC3+MIC4 LEFT.
    These are *unsynchronized* I2S buses, so this estimates energy difference,
    not beamforming, phase or front/back discrimination.
    """
    def __init__(self, threshold_db=3.0, floor=0.008, gains=(1., 1., 1., 1.),
                 noise_powers=(0., 0., 0., 0.)):
        self.buf = [deque(maxlen=32) for _ in range(4)]
        self.threshold = threshold_db
        self.floor = floor
        self.gains = np.asarray(gains, dtype=np.float64)
        self.noise = np.asarray(noise_powers, dtype=np.float64)

    def feed(self, group: int, stereo: np.ndarray):
        norm = stereo.astype(np.float32) / 32768.0
        for j in range(2):
            val = norm[:, j] * self.gains[2 * group + j]
            self.buf[2 * group + j].append(float(np.mean(val * val)))

    def direction(self) -> tuple[str, float | None]:
        if any(len(b) < 8 for b in self.buf):
            return "UNKNOWN", None
        powers = [max(0.0, float(np.mean(b)) - self.noise[i]) for i, b in enumerate(self.buf)]
        left, right = group_powers(powers)
        if max(left, right) < self.floor * self.floor:
            return "UNKNOWN", None
        db = energy_difference(left, right)
        return classify(db, self.threshold), db


class OLEDPublisher:
    def __init__(self, writer: asyncio.StreamWriter):
        self.writer = writer
        self.queue: asyncio.Queue[tuple[int, bytes]] = asyncio.Queue(maxsize=6)
        self.rev = 0

    def enqueue(self, screen: int, frame: bytes):
        self.rev += 1
        # Coalesce overdue frames; never block audio network ingestion on I2C.
        if self.queue.full():
            self.queue.get_nowait()
        self.queue.put_nowait((screen, encode_display(screen, self.rev, frame)))

    async def serve(self):
        while True:
            _, packet = await self.queue.get()
            self.writer.write(packet)
            await self.writer.drain()


def make_backend(args):
    if args.backend == "demo":
        return DemoBackend()
    if args.backend == "whisper":
        return WhisperBackend(args.model, args.device, args.compute_type, args.vad_rms,
                              model_instance=getattr(args, "loaded_whisper", None))
    if not args.adapter:
        raise ValueError("--backend adapter requires --adapter module:function")
    return ExternalBackend(args.adapter)


async def device_connection(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, args):
    address = writer.get_extra_info("peername")
    LOG.info("incoming connection %s", address)
    publishing_task = None
    audio_task = None
    acquired = False
    try:
        raw = await asyncio.wait_for(reader.readexactly(AUTH.size), timeout=6)
        magic, token = AUTH.unpack(raw)
        actual = token.rstrip(b"\0").decode("ascii", errors="ignore")
        if magic != MAGIC or actual != args.token or args.active_session:
            writer.write(b"NOPE")
            await writer.drain()
            LOG.warning("rejected device %s (bad protocol/auth)", address)
            return
        args.active_session = True
        acquired = True
        writer.write(b"OKAY")
        await writer.drain()
        LOG.info("authenticated ESP32-S3 %s", address)
        backend = make_backend(args)
        out = OLEDPublisher(writer)
        publishing_task = asyncio.create_task(out.serve())
        out.enqueue(0, render_caption("VoVi 연결 완료", final=False))
        out.enqueue(1, render_emotion_direction())
        estimator = DirectionEstimator(args.direction_db, args.direction_floor,
                                       tuple(args.mic_gain), tuple(args.noise_power))
        mixer = (WeightedMicMixer(args.mic_gain, args.noise_power, args.direction_floor)
                 if args.stt_input == "weighted" else None)
        LOG.info("STT input: %s; direction frame: %s", args.stt_input, DIRECTION_FRAME)
        last_mix_log = 0.0
        seq_last = [None, None]
        end_last = [None, None]
        chunkbuf: list[np.ndarray] = []
        buffered_frames = 0
        audio_queue: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=args.audio_queue)
        emotion = "neutral"
        direction = "UNKNOWN"
        last_arrow_sent = 0.0

        async def audio_worker():
            nonlocal emotion
            while True:
                mono = await audio_queue.get()
                events = await backend.on_audio(mono)
                for event in events:
                    if not isinstance(event, Caption):
                        raise TypeError("invalid caption event")
                    if not event.text.strip():
                        continue
                    emotion = event.emotion
                    out.enqueue(0, render_caption(event.text, event.style_tokens, event.final))
                    out.enqueue(1, render_emotion_direction(emotion, direction))
                    LOG.info("%s STT: %s [emotion=%s]", "final" if event.final else "partial",
                             event.text, event.emotion)
        audio_task = asyncio.create_task(audio_worker())

        while True:
            header = await reader.readexactly(AUDIO.size)
            magic, kind, group, samples, sequence, first = AUDIO.unpack(header)
            if magic != MAGIC or kind != 0 or group > 1 or samples == 0 or samples > AUDIO_SAMPLES:
                raise ValueError("invalid audio header")
            payload = await reader.readexactly(samples * 4)
            packet = decode_audio(header, payload)
            if seq_last[group] is not None:
                if packet.seq != (seq_last[group] + 1) & 0xFFFFFFFF or packet.first != end_last[group]:
                    raise ValueError(f"group{group} dropped/reordered audio: seq={packet.seq}, first={packet.first}")
            seq_last[group] = packet.seq
            end_last[group] = packet.first + samples
            stereo = np.frombuffer(packet.stereo, dtype="<i2").reshape((-1, 2))
            estimator.feed(group, stereo)
            new_direction, db = estimator.direction()
            now = time.monotonic()
            if ((new_direction != direction and (direction == "UNKNOWN" or now - last_arrow_sent >= 0.2))
                or now - last_arrow_sent > 1.5):
                direction = new_direction
                out.enqueue(1, render_emotion_direction(emotion, direction, db))
                last_arrow_sent = now
            if mixer is not None:
                mono_blocks = mixer.feed(group, stereo)
                if mono_blocks and now - last_mix_log >= 5:
                    LOG.info("Mix MIC1..4 weights=%s, clock correction=%+.0f ppm",
                             np.round(mixer.weights, 3).tolist(), mixer.rate_adjustment * 1e6)
                    last_mix_log = now
            else:
                mono_blocks = [stereo[:, 0].astype(np.float32) / 32768.0] if group == 0 else []
            for mono in mono_blocks:
                chunkbuf.append(mono)
                buffered_frames += len(mono)
                while buffered_frames >= args.stt_chunk:
                    full = np.concatenate(chunkbuf)
                    audio_queue.put_nowait(full[:args.stt_chunk])  # overflow is fatal, never silent
                    rest = full[args.stt_chunk:]
                    chunkbuf = [rest] if len(rest) else []
                    buffered_frames = len(rest)
            if audio_task.done():
                raise RuntimeError(f"audio worker terminated: {audio_task.exception()}")
            if publishing_task.done():
                raise RuntimeError(f"OLED sender terminated: {publishing_task.exception()}")
    except asyncio.IncompleteReadError:
        LOG.info("device disconnected %s", address)
    except asyncio.QueueFull:
        LOG.error("STT queue overflow: disconnecting instead of losing samples silently")
    except Exception:
        LOG.exception("device session ended with error")
    finally:
        if acquired:
            args.active_session = False
        for task in (audio_task, publishing_task):
            if task:
                task.cancel()
        for task in (audio_task, publishing_task):
            if task:
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        writer.close()
        with contextlib.suppress(Exception):
            await writer.wait_closed()


async def main(args):
    if len(args.token.encode("ascii")) > 32 or not args.token or args.token == "CHANGE_ME_BEFORE_USE":
        raise ValueError("Use a non-default, max 32-character ASCII --token")
    # Fail early if the host lacks a Korean font or backend dependency.
    font(13)
    args.active_session = False
    if args.backend == "whisper":
        from faster_whisper import WhisperModel
        LOG.info("Loading Whisper %s once before accepting device audio", args.model)
        args.loaded_whisper = await asyncio.to_thread(WhisperModel, args.model,
                                                     device=args.device, compute_type=args.compute_type)
        LOG.info("Whisper loaded; device server ready")
    server = await asyncio.start_server(lambda r, w: device_connection(r, w, args), args.host, args.port,
                                        limit=16384)
    LOG.info("PC listener %s:%s (backend=%s; do not expose port to internet)", args.host, args.port, args.backend)
    async with server:
        await server.serve_forever()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", default=8765, type=int)
    p.add_argument("--token", default=os.environ.get("VOVI_TOKEN", ""))
    p.add_argument("--backend", choices=["demo", "whisper", "adapter"], default="demo")
    p.add_argument("--adapter", default="", help="module:function creating your existing LiveSession wrapper")
    p.add_argument("--model", default="large-v3-turbo")
    p.add_argument("--device", default="auto")
    p.add_argument("--compute-type", default="default")
    p.add_argument("--vad-rms", type=float, default=0.012)
    p.add_argument("--stt-input", choices=["mic1", "weighted"], default="mic1",
                   help="mic1 (original) or experimental four-mic energy-weighted mono mix")
    p.add_argument("--direction-db", type=float, default=3.0)
    p.add_argument("--direction-floor", type=float, default=0.008)
    p.add_argument("--mic-gain", nargs=4, type=float, default=[1, 1, 1, 1])
    p.add_argument("--noise-power", nargs=4, type=float, default=[0, 0, 0, 0])
    p.add_argument("--stt-chunk", type=int, default=8000)
    p.add_argument("--audio-queue", type=int, default=12)
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    try:
        asyncio.run(main(args))
    except KeyboardInterrupt:
        pass
