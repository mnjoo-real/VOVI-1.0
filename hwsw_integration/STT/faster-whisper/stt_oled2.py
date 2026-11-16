"""Laptop microphone -> faster-whisper -> live transcript on OLED2 of the ESP32-S3.

Reuses the CPU pipeline modules (wire protocol, renderer, microphone capture,
Whisper endpointing). The ESP32 firmware is unchanged: it connects, authenticates,
streams its 4-mic audio (read and discarded here) and displays the frames we send.

Run from the project root, see STT/README.md:
    .\\STT\\run.cmd --model small --token vovi_local_development_42
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "CPU"))

from pc.backends import Caption, WhisperBackend  # noqa: E402
from pc.local_mic import LocalMicrophone, list_inputs, select_input  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from pc.protocol import (AUDIO, AUDIO_SAMPLES, AUTH, HEIGHT, MAGIC, WIDTH, bitpack_ssd1306,  # noqa: E402
                         bitunpack_ssd1306, encode_display)
from pc.render import font  # noqa: E402

LOG = logging.getLogger("vovi.stt")
OLED2 = 1  # protocol screen id: 0 = OLED1, 1 = OLED2


MAX_SIZE, MIN_SIZE, MARGIN = 40, 12, 2


def _wrap(draw, text: str, f, max_w: int) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        # Break a word that is wider than a whole line into characters.
        pieces = [word] if draw.textlength(word, font=f) <= max_w else list(word)
        for i, piece in enumerate(pieces):
            sep = " " if cur and i == 0 else ""
            if cur and draw.textlength(cur + sep + piece, font=f) > max_w:
                lines.append(cur)
                cur = piece
            else:
                cur += sep + piece
    if cur:
        lines.append(cur)
    return lines


def render_transcript(text: str) -> bytes:
    """Transcript only, in the largest font that fits; if even the smallest overflows,
    show the newest lines."""
    im = Image.new("1", (WIDTH, HEIGHT), 0)
    d = ImageDraw.Draw(im)
    max_w, max_h = WIDTH - 2 * MARGIN, HEIGHT - 2 * MARGIN
    for size in range(MAX_SIZE, MIN_SIZE - 1, -1):
        f = font(size)
        step = int(size * 1.2)
        lines = _wrap(d, text, f, max_w)
        if len(lines) * step <= max_h or size == MIN_SIZE:
            lines = lines[-max(1, max_h // step):]
            break
    y = MARGIN + (max_h - len(lines) * step) // 2
    for line in lines:
        d.text((MARGIN, y), line, font=f, fill=1)
        y += step
    return bitpack_ssd1306(im)


def render_dots(count: int) -> bytes:
    """Loading indicator: `count` (0-3) filled dots in a row of three slots."""
    im = Image.new("1", (WIDTH, HEIGHT), 0)
    d = ImageDraw.Draw(im)
    for i in range(count):
        cx = WIDTH // 2 + (i - 1) * 12
        d.ellipse((cx - 2, HEIGHT // 2 - 2, cx + 2, HEIGHT // 2 + 2), fill=1)
    return bitpack_ssd1306(im)


class FrameSink:
    """Sends frames to one OLED (if a device is connected) and mirrors them to a PNG.

    A transcript stays up for `hold_sec` after its last update, then the loading
    dots take over until the next transcript arrives.
    """

    def __init__(self, screen: int, writer: asyncio.StreamWriter | None, png: Path | None,
                 hold_sec: float = 3.0):
        self.screen = screen
        self.writer = writer
        self.png = png
        self.hold_sec = hold_sec
        self.revision = 0
        self.last_text = None
        self.last_caption = None  # monotonic time of the last transcript update
        self.lock = asyncio.Lock()

    async def _send(self, frame: bytes):
        async with self.lock:
            if self.png is not None:
                await asyncio.to_thread(self._save_png, frame)
            if self.writer is not None:
                self.revision += 1
                self.writer.write(encode_display(self.screen, self.revision, frame))
                await self.writer.drain()

    async def show(self, text: str, final: bool):
        self.last_caption = time.monotonic()
        if text == self.last_text:
            return
        self.last_text = text
        await self._send(render_transcript(text))

    async def animate_idle(self, step_sec: float = 0.8):
        """Dots appear one by one, then clear, while no transcript is on screen."""
        count = 0
        while True:
            idle = (self.last_caption is None
                    or time.monotonic() - self.last_caption >= self.hold_sec)
            if idle:
                self.last_text = None
                await self._send(render_dots(count))
                count = (count + 1) % 4
            else:
                count = 0
            await asyncio.sleep(step_sec)

    def _save_png(self, frame: bytes):
        self.png.parent.mkdir(parents=True, exist_ok=True)
        bitunpack_ssd1306(frame).resize((512, 256), resample=0).save(self.png)


async def transcribe(mic_config, backend: WhisperBackend, sink: FrameSink, args):
    """Mic -> Whisper -> OLED. Returns only on error; the caller cancels it."""
    audio_queue: asyncio.Queue = asyncio.Queue(maxsize=args.audio_queue)
    mic_task = asyncio.create_task(LocalMicrophone(mic_config).run(audio_queue, args.stt_chunk),
                                   name="laptop_microphone")
    idle_task = asyncio.create_task(sink.animate_idle(), name="loading_dots")
    try:
        while True:
            get_task = asyncio.create_task(audio_queue.get())
            done, _ = await asyncio.wait({get_task, mic_task}, return_when=asyncio.FIRST_COMPLETED)
            if idle_task.done():
                idle_task.result()
            if mic_task in done:
                get_task.cancel()
                mic_task.result()
                raise RuntimeError("microphone task stopped unexpectedly")
            for event in await backend.on_audio(get_task.result()):
                if not isinstance(event, Caption) or not event.text.strip():
                    continue
                LOG.info("%s: %s", "FINAL" if event.final else "live ", event.text)
                await sink.show(event.text, event.final)
    finally:
        mic_task.cancel()
        idle_task.cancel()
        await asyncio.gather(mic_task, idle_task, return_exceptions=True)


async def drain_device(reader: asyncio.StreamReader):
    """Read and discard the ESP32 audio stream so its TCP send buffer never fills."""
    while True:
        header = await asyncio.wait_for(reader.readexactly(AUDIO.size), timeout=5)
        magic, kind, group, samples, _, _ = AUDIO.unpack(header)
        if magic != MAGIC or kind != 0 or group > 1 or not 1 <= samples <= AUDIO_SAMPLES:
            raise ValueError("invalid audio header from device")
        await asyncio.wait_for(reader.readexactly(samples * 4), timeout=5)


def make_backend(args) -> WhisperBackend:
    return WhisperBackend(args.model, "cpu", args.compute_type, args.vad_rms,
                          silence_sec=args.silence_sec, max_sec=args.max_sec,
                          model_instance=args.loaded_whisper)


async def run_session(tasks_factory):
    tasks = tasks_factory()
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def device_connection(reader, writer, args):
    address = writer.get_extra_info("peername")
    LOG.info("incoming connection %s", address)
    acquired = False
    try:
        raw = await asyncio.wait_for(reader.readexactly(AUTH.size), timeout=6)
        magic, token = AUTH.unpack(raw)
        actual = token.rstrip(b"\0").decode("ascii", errors="ignore")
        if magic != MAGIC or actual != args.token or args.active_session:
            writer.write(b"NOPE")
            await writer.drain()
            LOG.warning("rejected device %s (bad protocol/auth or session busy)", address)
            return
        args.active_session = acquired = True
        writer.write(b"OKAY")
        await writer.drain()
        LOG.info("authenticated ESP32-S3 %s; transcript -> OLED%d", address, args.screen + 1)
        sink = FrameSink(args.screen, writer, args.png, args.hold_sec)
        await run_session(lambda: [
            asyncio.create_task(drain_device(reader), name="esp32_audio_drain"),
            asyncio.create_task(transcribe(args.mic_config, make_backend(args), sink, args),
                                name="stt"),
        ])
    except asyncio.IncompleteReadError:
        LOG.info("device disconnected %s", address)
    except Exception:
        LOG.exception("device session ended with error")
    finally:
        if acquired:
            args.active_session = False
        writer.close()
        with contextlib.suppress(Exception):
            await writer.wait_closed()


async def main(args):
    if args.list_mics:
        list_inputs()
        return
    args.mic_config = select_input(args.mic_device, args.mic_samplerate)
    font(13)  # fail early without a Korean font
    from faster_whisper import WhisperModel
    LOG.info("Loading Whisper %s (%s) on CPU", args.model, args.compute_type)
    args.loaded_whisper = await asyncio.to_thread(WhisperModel, args.model, device="cpu",
                                                  compute_type=args.compute_type)
    LOG.info("Whisper loaded")
    args.active_session = False

    if args.no_device:
        LOG.info("--no-device: no ESP32 needed; transcript is logged and saved to %s", args.png)
        sink = FrameSink(args.screen, None, args.png, args.hold_sec)
        await transcribe(args.mic_config, make_backend(args), sink, args)
        return

    if not args.token or len(args.token.encode("ascii")) > 32:
        raise ValueError("Use a non-empty ASCII --token of at most 32 characters")
    server = await asyncio.start_server(lambda r, w: device_connection(r, w, args),
                                        args.host, args.port, limit=16384)
    LOG.info("Waiting for ESP32 on %s:%s (same token/IP as the firmware config)", args.host, args.port)
    async with server:
        await server.serve_forever()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--token", default=os.environ.get("VOVI_TOKEN", ""))
    p.add_argument("--model", default="small", help="faster-whisper model name or path")
    p.add_argument("--compute-type", default="int8")
    p.add_argument("--screen", type=int, choices=[0, 1], default=OLED2,
                   help="target OLED (0 = OLED1, 1 = OLED2; default 1)")
    p.add_argument("--list-mics", action="store_true", help="list input devices and exit")
    p.add_argument("--mic-device", type=lambda v: int(v) if v.isdecimal() else v)
    p.add_argument("--mic-samplerate", type=int)
    p.add_argument("--vad-rms", type=float, default=0.012, help="speech start/stop RMS threshold")
    p.add_argument("--silence-sec", type=float, default=0.6, help="silence that ends an utterance")
    p.add_argument("--max-sec", type=float, default=8.0, help="force an utterance end after this long")
    p.add_argument("--stt-chunk", type=int, default=8000, help="samples per mic chunk (16 kHz)")
    p.add_argument("--audio-queue", type=int, default=12)
    p.add_argument("--hold-sec", type=float, default=3.0,
                   help="seconds a transcript stays up before the loading dots return")
    p.add_argument("--no-device", action="store_true",
                   help="skip the ESP32; test mic + Whisper + rendering only")
    p.add_argument("--png", type=Path, default=ROOT / "STT" / "output" / "oled2_latest.png",
                   help="also save the latest frame here (use --png '' to disable)")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    if not str(args.png):
        args.png = None
    return args


if __name__ == "__main__":
    args = parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(main(args))
