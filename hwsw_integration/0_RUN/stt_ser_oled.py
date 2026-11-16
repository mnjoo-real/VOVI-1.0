"""Laptop microphone -> caption on OLED2 + emotion emoji on OLED1 (D0_embedding on a Colab GPU).

Two ways to get the caption (--engine):
  remote-d0   one utterance -> ONE request to Colab -> the GPU returns the transcript (Whisper) and the
              emotion (D0_embedding) of that same utterance; caption and emoji appear together.
              Captions arrive once the utterance has ended (no live partials).
  sensevoice  local streaming-ish STT (STT/SenseVoiceSmall) shows live partials while D0 runs separately
  zipformer   local streaming STT (STT/zipformer), likewise
The emoji is neutral by default, switches to a detected emotion for --emoji-hold-sec, then returns.

STT/oled_common.py supplies the ESP32 session, caption rendering and CLI; only its
`transcribe` loop is replaced here. Without --no-device an ESP32 must connect (same protocol
as STT/); with it, both screens are PNG files.
"""
from __future__ import annotations

import asyncio
import importlib.util
import os
import sys
import time
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (ROOT / "STT", ROOT, ROOT / "SER" / "SenseVoiceSmall", HERE):
    sys.path.insert(0, str(p))

import oled_common  # noqa: E402
import ser_oled1  # noqa: E402
import speech_style  # noqa: E402
import ahn_live  # noqa: E402  (STT/ahn_live.py: shared Ahn settings)
from oled_common import LOG, Caption  # noqa: E402
from pc.server import DirectionEstimator  # noqa: E402
from pc.protocol import ENERGY, KIND_ENERGY, KIND_PCM, REPLY_ENERGY, REPLY_PCM, payload_size  # noqa: E402
from pc import noise_profile  # noqa: E402

OUTPUT_DIR = HERE / "output"  # oled1_latest.png (emoji) and oled2_latest.png (caption), rewritten live
REMOTE = "remote-d0"
LOCAL_ENGINES = {"sensevoice": ROOT / "STT" / "SenseVoiceSmall" / "stt_oled2.py",
                 "sensevoice_ahn": ROOT / "STT" / "SenseVoiceSmall" / "ahn_oled2.py",
                 "returnzero": ROOT / "STT" / "returnzero" / "rtzr_oled2.py",
                 "zipformer": ROOT / "STT" / "zipformer" / "stt_oled2.py"}


def load_engine(name: str):
    folder = str(LOCAL_ENGINES[name].parent)  # engines import their siblings (ahn_oled2 -> stt_oled2)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    spec = importlib.util.spec_from_file_location(f"stt_engine_{name}", LOCAL_ENGINES[name])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DirectionHub:
    """Wearer-relative LEFT / RIGHT / CENTER from the ESP32's four microphones, shared between the
    audio reader task and the OLED1 screen. Uses CPU/pc's DirectionEstimator unchanged: MIC1+2 are
    RIGHT, MIC3+4 are LEFT, decided by the energy difference. UNKNOWN (quiet / warming up / no ESP32)
    shows no arrow, like CENTER."""

    def __init__(self):
        self.settings = dict(threshold_db=3.0, floor=0.008, gains=(1., 1., 1., 1.), noise_powers=(0., 0., 0., 0.),
                             highpass_hz=150.0, offset_db=0.0, mics="all")
        self.forced = None
        self.estimator = None
        self.value, self.changed_at = "UNKNOWN", 0.0

    def configure(self, args):
        self.settings = dict(threshold_db=args.direction_db, floor=args.direction_floor,
                             gains=tuple(args.mic_gain), noise_powers=tuple(args.noise_power),
                             highpass_hz=args.direction_highpass, offset_db=args.direction_offset_db,
                             mics=args.direction_mics)
        self.forced = args.force_direction

    def start(self):  # a new ESP32 session
        self.estimator = DirectionEstimator(**self.settings)
        self.value, self.changed_at = "UNKNOWN", 0.0

    def stop(self):
        self.estimator, self.value = None, "UNKNOWN"

    def reset_group(self, group: int):
        if self.estimator is not None:
            self.estimator.reset_group(group)

    def feed(self, group: int, stereo: np.ndarray):
        if self.estimator is None:
            return
        self.estimator.feed(group, stereo)
        self._update()

    def feed_energy(self, group: int, mean_squares):
        if self.estimator is None:
            return
        self.estimator.feed_energy(group, mean_squares)
        self._update()

    def _update(self):
        new, db = self.estimator.direction()
        now = time.monotonic()
        # same rule as CPU/pc/server.py: leave UNKNOWN at once, otherwise change at most every 0.2 s
        if new != self.value and (self.value == "UNKNOWN" or now - self.changed_at >= 0.2):
            self.value, self.changed_at = new, now
            LOG.info("direction -> %s%s", new, "" if db is None else
                     f" (D {db:+.2f} dB, centred {db - self.estimator.offset:+.2f} dB)")

    def current(self) -> str:
        return self.forced or self.value


DIRECTION = DirectionHub()
ENERGY_STREAM_HIGHPASS_HZ = 150.0  # fixed in the firmware's energy stream


def resolve_noise_settings(args):
    """--noise-profile fills --direction-floor / --noise-power unless they were given explicitly."""
    highpass = ENERGY_STREAM_HIGHPASS_HZ if args.direction_stream == "energy" else args.direction_highpass
    profile = None
    if args.noise_profile:
        profile = noise_profile.load(args.noise_profile, highpass, args.mic_gain)
    if args.direction_floor is None:
        args.direction_floor = (noise_profile.floor_for(profile, args.direction_mics) if profile
                                else (0.002 if highpass else 0.008))
    if args.noise_power is None:
        args.noise_power = profile["noise_power"] if profile else [0.0] * 4
    LOG.info("direction: %s stream, mics %s, offset %+.2f dB, threshold +/-%.2f dB, silence floor %.5f, "
             "noise power %s%s", args.direction_stream, args.direction_mics, args.direction_offset_db,
             args.direction_db, args.direction_floor, " ".join(f"{p:.2e}" for p in args.noise_power),
             f" (from {args.noise_profile})" if profile else " (no --noise-profile)")


async def read_device_audio(reader: asyncio.StreamReader):
    """Replaces oled_common.drain_device: still consumes the ESP32 audio stream so its TCP buffer
    never fills, and now also feeds the direction estimator. Accepts the PCM stream (reply OKAY) and
    the per-mic energy stream (reply OKEN, --direction-stream energy)."""
    DIRECTION.start()
    ends = [None, None]
    try:
        while True:
            header = await asyncio.wait_for(reader.readexactly(oled_common.AUDIO.size), timeout=12)
            magic, kind, group, samples, _, first = oled_common.AUDIO.unpack(header)
            if (magic != oled_common.MAGIC or kind not in (KIND_PCM, KIND_ENERGY) or group > 1
                    or not 1 <= samples <= oled_common.AUDIO_SAMPLES):
                raise ValueError("invalid audio header from device")
            payload = await asyncio.wait_for(reader.readexactly(payload_size(kind, samples)), timeout=12)
            if ends[group] is not None and first > ends[group]:
                # the firmware dropped the oldest audio during a Wi-Fi stall; don't mix stale levels
                LOG.debug("group%d: %.2f s of direction audio dropped by the device", group,
                          (first - ends[group]) / 16000)
                DIRECTION.reset_group(group)
            ends[group] = first + samples
            if kind == KIND_ENERGY:
                DIRECTION.feed_energy(group, ENERGY.unpack(payload))
            else:
                DIRECTION.feed(group, np.frombuffer(payload, dtype="<i2").reshape(-1, 2))
    finally:
        DIRECTION.stop()


def fixed_size_renderer(size: int):
    """Caption renderer with ONE font size for every caption (oled_common's picks the largest size
    that fits, so short captions came out big and long ones small). Text wraps to the same line
    width; when it needs more lines than fit, only the newest lines are shown, at the same size."""
    font, step = oled_common.font(size), int(size * 1.2)
    max_w = oled_common.WIDTH - 2 * oled_common.MARGIN
    max_h = oled_common.HEIGHT - 2 * oled_common.MARGIN
    max_lines = max(1, max_h // step)

    def render(text: str) -> bytes:
        im = oled_common.Image.new("1", (oled_common.WIDTH, oled_common.HEIGHT), 0)
        draw = oled_common.ImageDraw.Draw(im)
        lines = oled_common._wrap(draw, text, font, max_w)[-max_lines:]
        y = oled_common.MARGIN + (max_h - len(lines) * step) // 2  # block centered vertically
        for line in lines:
            draw.text((oled_common.MARGIN, y), line, font=font, fill=1)
            y += step
        return oled_common.bitpack_ssd1306(im)

    return render


class EmojiSink(oled_common.FrameSink):
    """FrameSink for OLED1 that is fed finished frames (no transcript / idle dots)."""

    async def show_frame(self, frame: bytes):
        await self._send(frame)


class NullBackend:
    """remote-d0 has no local STT: captions come from the server together with the emotion."""

    async def on_audio(self, mono):
        return []


async def transcribe_with_ser(mic_config, backend, sink: oled_common.FrameSink, args):
    """Mic -> utterance endpointer -> D0 on Colab (-> OLED1), plus STT (-> OLED2): from the server in
    remote-d0 mode, otherwise from the local engine. Returns only on error."""
    emoji_sink = EmojiSink(1 - args.screen, sink.writer, args.ser_png)
    screen = ser_oled1.EmojiScreen(emoji_sink.show_frame, args.emoji_hold_sec)
    end = ser_oled1.Endpointer(args.ser_vad_rms, args.ser_silence_sec, args.ser_min_sec, args.ser_max_sec)
    audio_queue: asyncio.Queue = asyncio.Queue(maxsize=args.audio_queue)
    jobs: asyncio.Queue = asyncio.Queue(maxsize=2)  # (utterance, start on the session clock) waiting for the GPU
    styler = speech_style.SpeechStyler(args) if args.joint and args.style == "ahn" else None  # one per session
    clock = 0  # samples consumed so far = the session clock

    async def joint(utterance, origin):
        """Caption and emoji of the same utterance, shown together."""
        try:
            result, info = await asyncio.to_thread(args.ser.analyze, utterance)
        except Exception as exc:  # e.g. network hiccup to Colab: skip this utterance, keep running
            LOG.warning("Colab request failed (%s: %s); skipping utterance", type(exc).__name__, exc)
            return
        text, label = (result.get("text") or "").strip(), result.get("label")
        caption = text
        if styler is not None and text:
            try:
                caption, stats = await asyncio.to_thread(styler.style, text, result.get("words"), utterance, origin)
                if stats and stats["warmup"]:
                    info += f", style warm-up {stats['counts']['duration']}/{styler.styler.config.warmup_units} words"
                elif stats is None:
                    info += ", no word times -> plain caption"
            except Exception:
                LOG.exception("speech style failed; showing the plain caption")
        LOG.info("FINAL: %s  |  %s %s [%s]  %s", caption or "(no text)", ser_oled1.VOVI_EMOJI.get(label, "·"),
                 label or result.get("status", "?"), args.ser.top_probs(), info)
        updates = []
        if caption:
            updates.append(sink.show(caption, True))
        if label is not None:  # None = uncertain / unavailable: keep whatever emoji is on screen
            updates.append(screen.apply(label))
        await asyncio.gather(*updates)

    async def ser_worker():
        while True:
            utterance, origin = await jobs.get()
            if args.joint:
                await joint(utterance, origin)
            else:
                await ser_oled1.classify(args.ser, utterance, screen)

    await screen.start()
    mic_task = asyncio.create_task(ser_oled1.TolerantMicrophone(mic_config).run(audio_queue, args.stt_chunk),
                                   name="laptop_microphone")
    idle_task = asyncio.create_task(sink.animate_idle(), name="loading_dots")
    ser_task = asyncio.create_task(ser_worker(), name="ser_worker")
    watched = {"microphone": mic_task, "loading dots": idle_task, "SER worker": ser_task}
    try:
        while True:
            get_task = asyncio.create_task(audio_queue.get())
            done, _ = await asyncio.wait({get_task, *watched.values()}, return_when=asyncio.FIRST_COMPLETED)
            for name, task in watched.items():
                if task in done:
                    get_task.cancel()
                    task.result()
                    raise RuntimeError(f"{name} task stopped unexpectedly")
            chunk = get_task.result()
            for event in await backend.on_audio(chunk):
                if not isinstance(event, Caption) or not event.text.strip():
                    continue
                LOG.info("%s: %s", "FINAL" if event.final else "live ", event.text)
                await sink.show(event.text, event.final)
            clock += len(chunk)
            if (utterance := end.feed(chunk)) is not None:
                if jobs.full():
                    jobs.get_nowait()
                    LOG.warning("Colab is behind (slow network/GPU?): dropped the oldest waiting utterance")
                # the utterance ends with this chunk, so it started len(utterance) samples before the clock
                jobs.put_nowait((utterance, max(0.0, (clock - len(utterance)) / speech_style.SAMPLE_RATE)))
            await screen.set_direction(DIRECTION.current())
            await screen.tick()
    finally:
        for task in watched.values():
            task.cancel()
        await asyncio.gather(*watched.values(), return_exceptions=True)


def build(engine) -> types.SimpleNamespace:
    """Engine facade understood by oled_common. engine=None -> remote-d0 (server does STT and SER)."""
    def add_args(p):
        p.add_argument("--engine", choices=[REMOTE, *LOCAL_ENGINES], default=REMOTE,
                       help="where the caption comes from (see module doc)")
        if engine is not None:
            engine.add_args(p)
        else:
            p.add_argument("--stt-chunk", type=int, default=3200, help="samples per mic chunk (16 kHz)")
            p.add_argument("--audio-queue", type=int, default=40)
        p.add_argument("--ser-url", help="https tunnel address printed by 0_RUN/colab_d0_server.ipynb")
        p.add_argument("--local-ser", choices=["sherpa", "sensevoice-bias", "d0"], default="sherpa",
                       help="emotion model without --ser-url (CPU): sherpa = SenseVoice tags from the STT model "
                            "(no extra install, leans neutral); sensevoice-bias = funasr SenseVoice with "
                            "--neutral-penalty; d0 = the Colab D0_embedding model on the CPU (torch)")
        p.add_argument("--ser-speaker", help="d0 only: speaker profile (STT/speakers/<name>.json, made by "
                       "SER/ser_speaker_profile.py); an emotion must beat that speaker's neutral readings")
        p.add_argument("--neutral-penalty", type=float, default=1.5,
                       help="sensevoice-bias: nats subtracted from NEUTRAL; higher = other emotions win more often")
        p.add_argument("--ser-token", default=os.environ.get("D0_TOKEN", ""),
                       help="bearer token printed by the notebook (or env D0_TOKEN)")
        p.add_argument("--ser-timeout", type=float, default=15.0, help="seconds to wait per Colab request")
        p.add_argument("--ser-vad-rms", type=float, default=0.012, help="utterance start/stop RMS threshold")
        p.add_argument("--ser-silence-sec", type=float, default=0.6, help="silence that ends an utterance")
        p.add_argument("--ser-min-sec", type=float, default=0.5, help="ignore shorter utterances")
        p.add_argument("--ser-max-sec", type=float, default=8.0, help="force an utterance end after this long")
        ahn_live.add_args(p)
        p.add_argument("--style", choices=["ahn", "plain"], default="ahn",
                       help="remote-d0 only: ahn = Ahn speech style markers (~ ! …) from pitch/volume/length/gaps; "
                            "plain = the transcript as is. Local engines always show plain text.")
        # Defaults = best 2026-10 calibration (MIC/data/10sec_energy: energy stream, 0.5 m, source at mic
        # height, MIC3 vs MIC1, held-out accuracy 0.85). Re-run MIC analyze/compare_mics to update them.
        p.add_argument("--direction-mics", choices=["all", "1_3", "2_4"], default="1_3",
                       help="microphones for left/right: 1_3 = MIC3 vs MIC1 (default, best calibrated), "
                            "all = MIC3+4 vs MIC1+2, 2_4 = MIC4 vs MIC2")
        p.add_argument("--direction-db", type=float, default=1.1,
                       help="arrow threshold: |MIC3+4 vs MIC1+2 energy difference - offset| in dB (same as CPU server)")
        p.add_argument("--direction-offset-db", type=float, default=-0.67,
                       help="D (dB) of a CENTER source from MIC analyze (mic/fit asymmetry); arrows use "
                            "offset +/- --direction-db")
        p.add_argument("--direction-floor", type=float,
                       help="silence RMS below which direction is unknown; default from --noise-profile, "
                            "else 0.002 (high-passed speech is ~0.002-0.005)")
        p.add_argument("--noise-profile", type=Path,
                       help="noise_profile.json (MIC\\run.cmd noise_profile) measured at this location: "
                            "sets --direction-floor and --noise-power")
        p.add_argument("--direction-highpass", type=float, default=150.0,
                       help="pcm stream only: high-pass cutoff (Hz) before direction energy. 0 = off")
        p.add_argument("--direction-stream", choices=["energy", "pcm"], default="energy",
                       help="energy (default): ESP32 sends per-mic energy only (150 Hz high-pass on the "
                            "device), ~37x less Wi-Fi traffic; needs the 2026-10 firmware. pcm: full audio")
        p.add_argument("--mic-gain", nargs=4, type=float, default=[1, 1, 1, 1], help="MIC1..4 gains")
        p.add_argument("--noise-power", nargs=4, type=float,
                       help="MIC1..4 noise power subtracted before direction; default from --noise-profile or 0")
        p.add_argument("--force-direction", choices=["LEFT", "RIGHT", "CENTER"],
                       help="always show this direction (preview without an ESP32); CENTER = no arrow")
        p.add_argument("--font-size", type=int, default=16,
                       help="caption font size in px, the same for every caption (16 = up to 3 lines of ~7 "
                            "Hangul; 0 = oled_common's automatic size that varies with text length)")
        p.add_argument("--emoji-hold-sec", type=float, default=5.0,
                       help="a non-neutral emoji stays this long, then back to neutral")
        p.add_argument("--ser-png", type=Path, default=OUTPUT_DIR / "oled1_latest.png",
                       help="latest OLED1 (emoji) frame (use --ser-png '' to disable)")
        p.set_defaults(png=OUTPUT_DIR / "oled2_latest.png")  # latest OLED2 (caption) frame; --png '' disables

    def load(args):
        # `--png ''` arrives as Path('') == Path('.'), which is truthy: treat it as "disabled"
        # (oled_common checks `not str(path)` and misses this). Runs before the sinks are created.
        args.ser_png = None if str(args.ser_png) in ("", ".") else args.ser_png
        args.png = None if args.png is None or str(args.png) in ("", ".") else args.png
        resolve_noise_settings(args)
        DIRECTION.configure(args)
        args.device_reply = REPLY_ENERGY if args.direction_stream == "energy" else REPLY_PCM
        if args.font_size:
            oled_common.render_transcript = fixed_size_renderer(args.font_size)  # FrameSink.show looks it up here
        args.joint = engine is None
        ser_oled1._frames()  # build/load the emoji frames before anything is on the clock
        model = None if engine is None else engine.load(args)
        if args.ser_url or engine is None:
            # health-checks the server; in remote-d0 mode it also returns each utterance's transcript
            args.ser = ser_oled1.RemoteD0(args.ser_url or "", args.ser_token, args.ser_timeout, transcribe=args.joint,
                                          words=args.joint and args.style == "ahn")
        else:
            # No Colab: emotion on the CPU with the same SenseVoice model as the local STT engine
            # (shared recognizer for --engine sensevoice; zipformer loads SenseVoice just for SER).
            # (sensevoice_ahn = the same SenseVoice STT with Ahn style on final captions, STT/SenseVoiceSmall/ahn_oled2.py)
            if args.local_ser == "d0":  # the Colab model, on the CPU (needs torch + transformers)
                args.ser = ser_oled1.LocalD0(speaker=args.ser_speaker)
            elif args.local_ser == "sensevoice-bias":  # funasr SenseVoice with the neutral penalty
                args.ser = ser_oled1.SenseVoiceSER(args.neutral_penalty)
            else:  # tags from the STT model itself; no extra install, leans NEUTRAL
                args.ser = ser_oled1.SherpaSenseVoiceSER(model if engine.NAME.startswith("sensevoice") else None)
            LOG.info("no --ser-url: STT = local %s, SER = local %s (CPU)", engine.NAME, args.local_ser)
        return model

    make_backend = (lambda model, args: NullBackend()) if engine is None else engine.make_backend
    name = "remote_d0" if engine is None else f"{engine.NAME}_d0"
    return types.SimpleNamespace(NAME=name, __doc__=__doc__, add_args=add_args, load=load, make_backend=make_backend)


if __name__ == "__main__":
    import argparse
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--engine", choices=[REMOTE, *LOCAL_ENGINES])
    pre.add_argument("--ser-url")
    pre.add_argument("--style", default="ahn")
    known = pre.parse_known_args()[0]
    # Without a Colab URL, default to the CPU path: SenseVoice STT (+ Ahn style on final captions
    # unless --style plain) and SenseVoice SER, all sherpa-onnx.
    chosen = known.engine or (REMOTE if known.ser_url else
                              "sensevoice" if known.style == "plain" else "sensevoice_ahn")
    oled_common.transcribe = transcribe_with_ser  # oled_common's main()/device_connection() look these up
    oled_common.drain_device = read_device_audio
    oled_common.run(build(None if chosen == REMOTE else load_engine(chosen)))
