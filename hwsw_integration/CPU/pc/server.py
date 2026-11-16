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
from .direction import DIRECTION_FRAME, MIC_PAIRS, classify, energy_difference, group_powers
from .filters import StreamingHighPass
from . import noise_profile
from .local_mic import LocalMicrophone, list_inputs, select_input
from .protocol import AUDIO, AUTH, MAGIC, AUDIO_SAMPLES, encode_display, decode_audio
from .render import render_caption, render_emotion_direction, font

LOG = logging.getLogger("vovi.server")


class DirectionEstimator:
    """0.5-second mean squared channel levels: wearer-relative MIC1+MIC2 RIGHT, MIC3+MIC4 LEFT.
    These are *unsynchronized* I2S buses, so this estimates energy difference,
    not beamforming, phase or front/back discrimination.
    """
    def __init__(self, threshold_db=3.0, floor=0.008, gains=(1., 1., 1., 1.),
                 noise_powers=(0., 0., 0., 0.), highpass_hz=0., offset_db=0., mics="all"):
        if mics not in MIC_PAIRS:
            raise ValueError(f"mics must be one of {sorted(MIC_PAIRS)}")
        self.mics = mics  # which microphones form PL / PR (see pc.direction.MIC_PAIRS)
        self.buf = [deque(maxlen=32) for _ in range(4)]
        # Recordings showed 65-96 % of quiet-room energy below 80 Hz; 0 disables the filter.
        self.highpass = [StreamingHighPass(highpass_hz) for _ in range(4)] if highpass_hz > 0 else None
        self.threshold = threshold_db
        self.offset = offset_db  # D of a CENTER source; LEFT/RIGHT thresholds are symmetric around it
        self.floor = floor
        self.gains = np.asarray(gains, dtype=np.float64)
        self.noise = np.asarray(noise_powers, dtype=np.float64)

    def feed(self, group: int, stereo: np.ndarray):
        norm = stereo.astype(np.float32) / 32768.0
        for j in range(2):
            channel = norm[:, j]
            if self.highpass is not None:
                channel = self.highpass[2 * group + j].process(channel)
            val = channel * self.gains[2 * group + j]
            self.buf[2 * group + j].append(float(np.mean(val * val)))

    def feed_energy(self, group: int, mean_squares):
        """Energy stream: the device already high-passed (150 Hz) and squared the signal; only the
        gains are applied here. `highpass_hz` does not apply to this path."""
        for j in range(2):
            self.buf[2 * group + j].append(float(mean_squares[j]) * float(self.gains[2 * group + j]) ** 2)

    def reset_group(self, group: int):
        """Forget one I2S bus's window after the device dropped audio, so stale levels do not mix in."""
        for mic in (2 * group, 2 * group + 1):
            self.buf[mic].clear()

    def direction(self) -> tuple[str, float | None]:
        if any(len(b) < 8 for b in self.buf):
            return "UNKNOWN", None
        # Remove at most 90 % of a mic's power as noise: with a single mic per side (mics="1_3") a quiet
        # MIC3 just under its noise level became 0 and gave D of -30..-44 dB (false RIGHT) in live tests.
        means = [float(np.mean(b)) for b in self.buf]
        powers = [max(p - self.noise[i], 0.1 * p) for i, p in enumerate(means)]
        left, right = group_powers(powers, self.mics)
        if max(left, right) < self.floor * self.floor:
            return "UNKNOWN", None
        db = energy_difference(left, right)
        return classify(db, self.threshold, self.offset), db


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
    tasks = []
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
        publishing_task = asyncio.create_task(out.serve(), name="oled_sender")
        tasks.append(publishing_task)
        out.enqueue(0, render_caption("VoVi 연결 완료", final=False))
        out.enqueue(1, render_emotion_direction())
        estimator = DirectionEstimator(args.direction_db, args.direction_floor,
                                       tuple(args.mic_gain), tuple(args.noise_power),
                                       getattr(args, "direction_highpass", 0.0),
                                       getattr(args, "direction_offset_db", 0.0),
                                       getattr(args, "direction_mics", "all"))
        mixer = (WeightedMicMixer(args.mic_gain, getattr(args, "mixer_noise_power", args.noise_power),
                                  getattr(args, "mixer_floor", args.direction_floor))
                 if args.stt_input == "weighted" else None)
        LOG.info("STT input: %s; direction frame: %s", args.stt_input, DIRECTION_FRAME)
        last_mix_log = 0.0
        last_direction_log = 0.0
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
        audio_task = asyncio.create_task(audio_worker(), name="stt_worker")
        tasks.append(audio_task)

        async def receive_audio():
            nonlocal chunkbuf, buffered_frames, direction, last_arrow_sent, last_mix_log, last_direction_log
            while True:
                header = await asyncio.wait_for(reader.readexactly(AUDIO.size), timeout=12)
                magic, kind, group, samples, sequence, first = AUDIO.unpack(header)
                if magic != MAGIC or kind != 0 or group > 1 or samples == 0 or samples > AUDIO_SAMPLES:
                    raise ValueError("invalid audio header")
                payload = await asyncio.wait_for(reader.readexactly(samples * 4), timeout=12)
                packet = decode_audio(header, payload)
                if seq_last[group] is not None:
                    if packet.seq != (seq_last[group] + 1) & 0xFFFFFFFF or packet.first != end_last[group]:
                        skipped = (packet.seq - seq_last[group]) & 0xFFFFFFFF
                        if packet.first <= end_last[group] or not 1 < skipped < 0x80000000:
                            raise ValueError(f"group{group} reordered/inconsistent audio: "
                                             f"seq={packet.seq}, first={packet.first}")
                        # Firmware drops the oldest audio during Wi-Fi stalls but keeps the session
                        # (captions/OLED share it). Skip the gap; restart this group's direction window.
                        LOG.warning("group%d: %.2f s of audio dropped by the device (Wi-Fi stall); continuing",
                                    group, (packet.first - end_last[group]) / 16000)
                        estimator.reset_group(group)
                seq_last[group] = packet.seq
                end_last[group] = packet.first + samples
                stereo = np.frombuffer(packet.stereo, dtype="<i2").reshape((-1, 2))
                estimator.feed(group, stereo)
                new_direction, db = estimator.direction()
                now = time.monotonic()
                if (getattr(args, "direction_log", False) and group == 1
                        and now - last_direction_log >= .5):
                    LOG.info("Direction estimate=%s D=%s threshold=+/-%.2f dB",
                             new_direction, "n/a (quiet or warming up)" if db is None else f"{db:+.2f} dB",
                             estimator.threshold)
                    last_direction_log = now
                if ((new_direction != direction and (direction == "UNKNOWN" or now - last_arrow_sent >= 0.2))
                    or now - last_arrow_sent > 1.5):
                    direction = new_direction
                    out.enqueue(1, render_emotion_direction(emotion, direction, db))
                    last_arrow_sent = now
                if args.stt_input == "laptop":
                    mono_blocks = []
                elif mixer is not None:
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

        receiver_task = asyncio.create_task(receive_audio(), name="esp32_receiver")
        tasks.append(receiver_task)
        if args.stt_input == "laptop":
            config = getattr(args, "mic_config", None) or select_input(args.mic_device, args.mic_samplerate)
            microphone = LocalMicrophone(config)
            tasks.append(asyncio.create_task(microphone.run(audio_queue, args.stt_chunk),
                                             name="laptop_microphone"))
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
        raise RuntimeError("audio session worker stopped unexpectedly")
    except asyncio.IncompleteReadError:
        LOG.info("device disconnected %s", address)
    except asyncio.QueueFull:
        LOG.error("STT queue overflow: disconnecting instead of losing samples silently")
    except Exception:
        LOG.exception("device session ended with error")
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if acquired:
            args.active_session = False
        writer.close()
        with contextlib.suppress(Exception):
            await writer.wait_closed()


async def main(args):
    if args.list_mics:
        list_inputs()
        return
    if args.stt_input == "laptop":
        args.mic_config = select_input(args.mic_device, args.mic_samplerate)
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
    p.add_argument("--device", choices=["cpu"], default="cpu",
                   help="this pipeline runs inference on CPU")
    p.add_argument("--compute-type", default="default")
    p.add_argument("--vad-rms", type=float, default=0.012)
    p.add_argument("--stt-input", choices=["mic1", "weighted", "laptop"], default="mic1",
                   help="mic1, four-mic weighted mix, or laptop microphone (ESP32 direction-only)")
    p.add_argument("--list-mics", action="store_true", help="list local microphone devices and exit")
    p.add_argument("--mic-device", type=lambda value: int(value) if value.isdecimal() else value,
                   help="local input device ID or name; default is the OS input device")
    p.add_argument("--mic-samplerate", type=int,
                   help="capture rate override; otherwise try 16000 then the device default")
    p.add_argument("--direction-db", type=float, default=3.0)
    p.add_argument("--direction-mics", choices=sorted(MIC_PAIRS), default="all",
                   help="microphones for left/right energy: all = MIC3+4 vs MIC1+2, 1_3 = MIC3 vs MIC1 "
                        "(best in the 2026-10 calibration), 2_4 = MIC4 vs MIC2")
    p.add_argument("--direction-offset-db", type=float, default=0.0,
                   help="D (dB) of a CENTER source from MIC analyze; LEFT/RIGHT thresholds are +/- "
                        "--direction-db around it")
    p.add_argument("--direction-log", action="store_true",
                   help="log direction and energy difference in dB every 0.5 seconds for calibration")
    p.add_argument("--direction-floor", type=float,
                   help="silence RMS threshold; default from --noise-profile, else 0.002 with the high-pass "
                        "(filtered speech is ~0.002-0.005) or 0.008 without it")
    p.add_argument("--noise-profile", help="noise_profile.json from MIC\\run.cmd noise_profile at this location; "
                                           "sets --direction-floor and --noise-power")
    p.add_argument("--direction-highpass", type=float, default=150.0,
                   help="high-pass cutoff in Hz applied before direction energy; 0 disables (default 150)")
    p.add_argument("--mic-gain", nargs=4, type=float, default=[1, 1, 1, 1])
    p.add_argument("--noise-power", nargs=4, type=float,
                   help="per-mic noise power subtracted before direction; default from --noise-profile or 0")
    p.add_argument("--stt-chunk", type=int, default=8000)
    p.add_argument("--audio-queue", type=int, default=12)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    if args.stt_chunk <= 0 or args.audio_queue <= 0:
        p.error("--stt-chunk and --audio-queue must be positive")
    if args.mic_samplerate is not None and args.mic_samplerate <= 0:
        p.error("--mic-samplerate must be positive")
    if not math.isfinite(args.direction_db) or args.direction_db < 0:
        p.error("--direction-db must be finite and nonnegative")
    if not math.isfinite(args.direction_offset_db):
        p.error("--direction-offset-db must be finite")
    if not math.isfinite(args.direction_highpass) or not 0 <= args.direction_highpass < 4000:
        p.error("--direction-highpass must be 0 (off) or between 0 and 4000 Hz")
    # The STT mic mixer works on unfiltered PCM: keep its previous defaults (0.008, no noise) unless
    # the user gave values explicitly; profile/high-pass values are for the direction path only.
    args.mixer_floor = args.direction_floor if args.direction_floor is not None else 0.008
    args.mixer_noise_power = args.noise_power if args.noise_power is not None else [0.0] * 4
    profile = None
    if args.noise_profile:
        try:
            profile = noise_profile.load(args.noise_profile, args.direction_highpass, args.mic_gain)
        except (OSError, ValueError) as exc:
            p.error(f"--noise-profile: {exc}")
    if args.direction_floor is None:
        args.direction_floor = (noise_profile.floor_for(profile, args.direction_mics) if profile
                                else (0.002 if args.direction_highpass else 0.008))
    if args.noise_power is None:
        args.noise_power = profile["noise_power"] if profile else [0.0] * 4
    return args


if __name__ == "__main__":
    args = parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    try:
        asyncio.run(main(args))
    except KeyboardInterrupt:
        pass
