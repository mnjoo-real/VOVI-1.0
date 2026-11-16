"""Receive the existing ESP32 Wi-Fi protocol and record labeled energy trials."""
from __future__ import annotations

import argparse
import asyncio
from collections import deque
import contextlib
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "CPU"))
from pc.protocol import (AUDIO, AUTH, ENERGY, KIND_ENERGY, KIND_PCM, MAGIC, REPLY_ENERGY, REPLY_PCM,
                         SAMPLE_RATE, decode_audio, encode_display, payload_size)
from pc.server import DirectionEstimator
from MIC.calibration import DIRECTION_FRAME, TrialFiles
from MIC.raw_capture import RawCapture
from MIC import preview
from pc import noise_profile


READ_TIMEOUT_S = 12  # Wi-Fi stalls of several seconds recover; the firmware send timeout is 10 s
PREVIEW_DIR = ROOT / "0_RUN" / "output"  # same files 0_RUN writes, so one image viewer shows both


def _quiet_closed_server_race(loop, context):
    """The ESP32 reconnects at once when a trial ends; Windows' proactor then reports an accept on the
    already-closed server as an AssertionError traceback. It is harmless, so keep the console clean."""
    if isinstance(context.get("exception"), AssertionError) and "_start_serving" in str(context.get("handle", "")):
        return
    loop.default_exception_handler(context)


async def record(args):
    asyncio.get_running_loop().set_exception_handler(_quiet_closed_server_race)
    done = asyncio.get_running_loop().create_future()
    claimed = False

    async def connection(reader, writer):
        nonlocal claimed
        trial = None
        raw_capture = None
        acquired = False
        status, error = "error", None
        try:
            magic, token = AUTH.unpack(await asyncio.wait_for(reader.readexactly(AUTH.size), 6))
            if magic != MAGIC or token.rstrip(b"\0") != args.token.encode("ascii") or claimed:
                writer.write(b"NOPE")
                await writer.drain()
                return
            claimed = acquired = True
            # OKEN: the firmware sends per-mic energy (150 Hz high-pass on the device) instead of PCM;
            # ~37x less Wi-Fi traffic, same direction values as the PCM path with --highpass 150.
            writer.write(REPLY_ENERGY if getattr(args, "stream", "pcm") == "energy" else REPLY_PCM)
            await writer.drain()
            metadata = {"label": args.label, "split": args.split, "source": args.source,
                        "distance_m": args.distance, "angle_deg": args.angle, "note": args.note,
                        "gains": args.mic_gain, "noise_power": args.noise_power,
                        "floor": args.floor, "threshold_db": args.threshold,
                        "seconds": args.seconds, "warmup_s": args.warmup,
                        "interval_s": args.interval, "window_packets": 32, "sample_rate": SAMPLE_RATE,
                        "oled_updates": not getattr(args, "no_oled", False),
                        "save_raw": getattr(args, "save_raw", False), "stream": getattr(args, "stream", "pcm"),
                        "highpass_hz": args.highpass, "offset_db": getattr(args, "offset_db", 0.0),
                        "noise_profile": getattr(args, "noise_profile_info", None)}
            trial = TrialFiles(args.output, metadata)
            if getattr(args, "save_raw", False):
                raw_capture = RawCapture(args.warmup, args.seconds)
            print(f"Authenticated. Label={args.label}, split={args.split}, output={trial.path}", flush=True)
            estimator = DirectionEstimator(args.threshold, args.floor, args.mic_gain, args.noise_power,
                                           args.highpass, getattr(args, "offset_db", 0.0))
            raw = [deque(maxlen=32) for _ in range(4)]
            gaps = trial.metadata.setdefault("gaps", [])
            sequences, ends, starts, totals = [None] * 2, [None] * 2, [None] * 2, [0, 0]
            next_row = int((args.warmup + args.interval) * SAMPLE_RATE)
            finish = int((args.warmup + args.seconds) * SAMPLE_RATE)
            revision = 0
            clock, processed_at = time.perf_counter, time.perf_counter()
            while True:
                header = await asyncio.wait_for(reader.readexactly(AUDIO.size), READ_TIMEOUT_S)
                waited_at = clock()
                if waited_at - processed_at > .2:
                    print(f"[diag] waited {waited_at - processed_at:.2f}s for ESP32 data "
                          f"(network/device stall)", file=sys.stderr, flush=True)
                magic, kind, group, samples, seq, first = AUDIO.unpack(header)
                if magic != MAGIC or kind not in (KIND_PCM, KIND_ENERGY) or group not in (0, 1) or not 1 <= samples <= 256:
                    raise ValueError("Invalid ESP32 audio header")
                payload = await asyncio.wait_for(reader.readexactly(payload_size(kind, samples)), READ_TIMEOUT_S)
                handling_started = clock()
                if handling_started - waited_at > .2:
                    print(f"[diag] waited {handling_started - waited_at:.2f}s for packet payload "
                          f"(network/device stall)", file=sys.stderr, flush=True)
                if sequences[group] is not None and (first != ends[group]
                                                     or seq != (sequences[group] + 1) & 0xffffffff):
                    skipped = (seq - sequences[group]) & 0xffffffff
                    if first <= ends[group] or not 1 < skipped < 0x80000000:
                        raise ValueError(f"Inconsistent/reordered audio from I2S group {group}; trial aborted")
                    # The firmware drops the oldest audio when Wi-Fi stalls; keep the trial and log the gap.
                    missing = first - ends[group]
                    gaps.append({"group": group, "at_s": round((ends[group] - starts[group]) / SAMPLE_RATE, 4),
                                 "missing_s": round(missing / SAMPLE_RATE, 4)})
                    print(f"[gap] I2S group {group}: {missing / SAMPLE_RATE:.2f}s of audio lost at "
                          f"{(ends[group] - starts[group]) / SAMPLE_RATE:.2f}s; continuing", file=sys.stderr, flush=True)
                    estimator.reset_group(group)  # windows restart after the gap
                    for mic in (2 * group, 2 * group + 1):
                        raw[mic].clear()
                if starts[group] is None:
                    starts[group] = first
                sequences[group], ends[group] = seq, first + samples
                totals[group] = ends[group] - starts[group]
                if kind == KIND_ENERGY:
                    estimator.feed_energy(group, ENERGY.unpack(payload))
                    for channel in range(2):  # unfiltered power/peak/clipping are not sent in energy mode
                        raw[group * 2 + channel].append((math.nan, math.nan, math.nan))
                else:
                    if raw_capture is not None:
                        raw_capture.add(group, first, payload)
                    pcm = np.frombuffer(decode_audio(header, payload).stereo, dtype="<i2").reshape(-1, 2)
                    estimator.feed(group, pcm)
                    normalized = pcm.astype(np.float32) / 32768
                    for channel in range(2):
                        values = normalized[:, channel]
                        raw[group * 2 + channel].append((float(np.mean(values * values)),
                            float(np.max(np.abs(values))), float(np.mean(np.abs(values) >= 32767 / 32768))))
                elapsed = min(totals) / SAMPLE_RATE
                if min(totals) >= next_row and all(len(buffer) >= 8 for buffer in raw):
                    measurements = []
                    for mic in range(4):
                        power = float(np.mean(estimator.buf[mic]))
                        adjusted = max(0., power - args.noise_power[mic])
                        measurements.append({"raw_power": float(np.mean([r[0] for r in raw[mic]])),
                            "gain_power": power, "noise_adjusted_power": adjusted, "rms": math.sqrt(adjusted),
                            "peak": max(r[1] for r in raw[mic]),
                            "clip_fraction": float(np.mean([r[2] for r in raw[mic]])),
                            "window_packets": len(raw[mic])})
                    db, prediction = trial.write(elapsed - args.warmup, measurements, ends, sequences,
                                                  args.threshold, args.floor, getattr(args, "offset_db", 0.0))
                    print(f"{elapsed - args.warmup:6.2f}s D={db:+7.2f} dB -> {prediction}", flush=True)
                    oled = not getattr(args, "no_oled", False)
                    png_dir = getattr(args, "png_dir", None)
                    if oled or png_dir:  # same screens as 0_RUN
                        caption = preview.caption(f"{args.label} 측정 → {prediction}")
                        arrow = preview.direction(prediction)
                        if png_dir:  # local preview; works with --no-oled (no Wi-Fi traffic)
                            preview.save(png_dir, arrow, caption)
                    if oled:
                        revision += 1
                        writer.write(encode_display(0, revision, caption))
                        writer.write(encode_display(1, revision, arrow))
                        await asyncio.wait_for(writer.drain(), 3)
                    next_row = min(totals) + int(args.interval * SAMPLE_RATE)
                processed_at = clock()
                if processed_at - handling_started > .2:
                    print(f"[diag] PC spent {processed_at - handling_started:.2f}s processing one packet "
                          f"(PC-side stall)", file=sys.stderr, flush=True)
                if min(totals) >= finish:
                    if trial.metadata["rows"] == 0:
                        raise ValueError("No measurement windows recorded")
                    status = "complete"
                    break
        except asyncio.CancelledError:
            status = "interrupted"
            raise
        except Exception as exc:
            error = exc
            print(f"Trial failed: {exc}", file=sys.stderr, flush=True)
        finally:
            # End device traffic before potentially expensive offline CSV export.
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
            try:
                if trial and raw_capture is not None:
                    print("Audio capture stopped. Exporting per-microphone raw CSV and WAV...", flush=True)
                    # No per-sample CSV formatting occurs in the live receive loop.
                    trial.metadata.update(raw_capture.export(trial.path))
                if trial:
                    gaps = trial.metadata.get("gaps", [])
                    trial.metadata["gap_total_s"] = round(sum(g["missing_s"] for g in gaps), 4)
                    if gaps:
                        print(f"Audio gaps: {len(gaps)}, {trial.metadata['gap_total_s']:.2f}s lost in total "
                              "(listed in metadata.json)", flush=True)
                    trial.close(status, error)
            except Exception as exc:
                status = "error"
                print(f"Cannot finalize CSV files: {exc}", file=sys.stderr, flush=True)
                if trial:
                    with contextlib.suppress(Exception):
                        trial.close(status, exc)
            if acquired and not done.done():
                done.set_result(status == "complete")

    tasks = set()

    def accept(reader, writer):
        task = asyncio.create_task(connection(reader, writer))
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    server = await asyncio.start_server(accept, args.host, args.port)
    print(f"Listening on {args.host}:{args.port}; stop the CPU server first. "
          f"Keep the source at {args.label} for warmup {args.warmup}s + measurement {args.seconds}s.", flush=True)
    print(f"Direction frame: {DIRECTION_FRAME}; MIC1/2=RIGHT, MIC3/4=LEFT (wearer).", flush=True)
    print(f"Silence floor {args.floor:.5f} RMS, noise power " + " ".join(f"{p:.2e}" for p in args.noise_power)
          + (f" (from {args.noise_profile})" if getattr(args, "noise_profile", None) else
             " (no --noise-profile)"), flush=True)
    if getattr(args, "no_oled", False):
        print("Diagnostic mode: OLED updates disabled; audio recording and direction calculation unchanged.", flush=True)
    if getattr(args, "save_raw", False):
        print("Raw PCM enabled: all four channels buffered in memory; CSV/WAV export runs after capture.", flush=True)
    try:
        async with server:
            # Timeout applies only while waiting for an authenticated device.
            waited = 0
            while not claimed and not done.done():
                await asyncio.sleep(.1)
                waited += .1
                if waited >= args.wait:
                    raise TimeoutError("No authenticated ESP32 connected; check Wi-Fi, PC IP and token")
            result = await done
            print("Trial complete." if result else "Trial incomplete; excluded from analysis.", flush=True)
            return result
    finally:
        for task in list(tasks):
            task.cancel()
        await asyncio.gather(*list(tasks), return_exceptions=True)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--token", default=os.environ.get("VOVI_TOKEN", ""))
    parser.add_argument("--label", required=True, type=str.upper, choices=["LEFT", "CENTER", "RIGHT", "NOISE"])
    parser.add_argument("--split", choices=["calibration", "validation"], default="calibration")
    parser.add_argument("--source", choices=["hardware", "simulator"], default="hardware")
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--warmup", type=float, default=1)
    parser.add_argument("--interval", type=float, default=.5)
    parser.add_argument("--wait", type=float, default=60)
    parser.add_argument("--distance", type=float, help="sound source distance in meters")
    parser.add_argument("--angle", type=float, help="source angle in degrees; record your angle convention in --note")
    parser.add_argument("--note", default="")
    parser.add_argument("--no-oled", action="store_true",
                        help="diagnostic recording without OLED rendering/transmission (no firmware change)")
    parser.add_argument("--png-dir", type=Path, default=PREVIEW_DIR,
                        help="write oled1_latest.png (direction) / oled2_latest.png (caption) here every row, "
                             "also with --no-oled; default 0_RUN/output, '' disables")
    parser.add_argument("--stream", choices=["pcm", "energy"], default="pcm",
                        help="energy: ESP32 sends per-mic energy only (~3 KB/s instead of ~127 KB/s; what 0_RUN "
                             "uses). Robust on busy Wi-Fi; no raw WAV, raw_power/peak/clip are blank")
    parser.add_argument("--save-raw", action="store_true",
                        help="save every received PCM16 sample to four raw CSVs and measurement-only WAVs")
    parser.add_argument("--highpass", type=float, default=150.0,
                        help="high-pass cutoff in Hz applied before the direction energy (gain_power and "
                             "later columns); 0 disables. raw_power/peak/clip and raw files stay unfiltered")
    parser.add_argument("--threshold", type=float, default=3)
    parser.add_argument("--offset-db", type=float, default=0.0,
                        help="CENTER offset for the live prediction/OLED only (d_db is stored unshifted); "
                             "from `analyze`")
    parser.add_argument("--noise-profile", type=Path,
                        help="noise_profile.json from `noise_profile`: sets --floor and --noise-power "
                             "(explicit --floor/--noise-power still win)")
    parser.add_argument("--floor", type=float,
                        help="silence RMS threshold; default from --noise-profile, else 0.002 with the "
                             "high-pass (filtered speech is ~0.002-0.005) or 0.008 without it")
    parser.add_argument("--mic-gain", type=float, nargs=4, default=[1.] * 4)
    parser.add_argument("--noise-power", type=float, nargs=4,
                        help="per-mic noise power subtracted before direction; default from --noise-profile or 0")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "data")
    args = parser.parse_args()
    if args.stream == "energy":
        if args.save_raw:
            parser.error("--save-raw needs --stream pcm (energy mode sends no audio samples)")
        if args.highpass != 150:
            parser.error("--stream energy uses the firmware's fixed 150 Hz high-pass; keep --highpass 150")
    if args.png_dir is not None and str(args.png_dir) in ("", "."):
        args.png_dir = None
    profile = None
    if args.noise_profile:
        try:
            profile = noise_profile.load(args.noise_profile, args.highpass, args.mic_gain)
        except (OSError, ValueError) as exc:
            parser.error(f"--noise-profile: {exc}")
    if args.floor is None:
        args.floor = noise_profile.floor_for(profile, "all") if profile else (.002 if args.highpass else .008)
    if args.noise_power is None:
        args.noise_power = profile["noise_power"] if profile else [0.] * 4
    args.noise_profile_info = ({"path": str(args.noise_profile), "source_trial": profile.get("source_trial"),
                                "floor": profile["floor"], "noise_power": profile["noise_power"]}
                               if profile else None)
    if not args.token.isascii() or not 1 <= len(args.token) <= 32 or args.token == "CHANGE_ME_BEFORE_USE":
        parser.error("provide the same non-default ASCII token as ESP32 (1-32 characters)")
    if any(not math.isfinite(v) or v <= 0 for v in [args.seconds, args.interval, args.wait]):
        parser.error("seconds, interval and wait must be positive and finite")
    if args.interval < .016 or args.seconds < args.interval or args.warmup < .512 or not math.isfinite(args.warmup):
        parser.error("interval >= .016, seconds >= interval and warmup >= .512 are required")
    if any(not math.isfinite(v) or v < 0 for v in [args.floor, args.threshold] + args.mic_gain + args.noise_power):
        parser.error("floor, threshold, gains and noise powers must be finite and nonnegative")
    if not math.isfinite(args.highpass) or not 0 <= args.highpass < 4000:
        parser.error("highpass must be 0 (off) or between 0 and 4000 Hz")
    if not any(args.mic_gain):
        parser.error("at least one microphone gain must be positive")
    if args.save_raw and (args.warmup + args.seconds) > 300:
        parser.error("--save-raw supports at most 300 seconds including warmup per trial")
    return args


if __name__ == "__main__":
    try:
        success = asyncio.run(record(arguments()))
        raise SystemExit(0 if success else 1)
    except KeyboardInterrupt:
        print("Recording interrupted; incomplete trials are excluded from threshold analysis.")
        raise SystemExit(130)
    except (OSError, TimeoutError) as exc:
        print(f"Cannot record: {exc}", file=sys.stderr)
        raise SystemExit(1)
