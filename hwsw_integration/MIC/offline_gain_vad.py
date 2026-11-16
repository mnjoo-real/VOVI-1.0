"""Offline check: per-microphone gain correction, then Silero VAD gating.

Uses the saved raw WAVs (--save-raw). CENTER speech fixes the gain; NOISE fixes the noise floor.
Nothing in recording, the runtime thresholds or the firmware is changed.
"""
import argparse
import json
import math
from pathlib import Path
import wave

import numpy as np
from faster_whisper.vad import VadOptions, get_speech_timestamps

from MIC.calibration import DIRECTION_FRAME, LABELS, choose_threshold, score

RATE, WINDOW, STEP = 16000, 8192, 8000  # 0.512 s windows every 0.5 s, as in record.py
BUSES = ((1, 2), (3, 4))  # MIC1/2 on I2S group 0, MIC3/4 on group 1 (not sample synchronized)


def find_trials(directory):
    found = {}
    for manifest in sorted(Path(directory).rglob("metadata.json")):
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        if (meta.get("status") != "complete" or meta.get("source") != "hardware"
                or meta.get("direction_frame") != DIRECTION_FRAME or not meta.get("raw_capture_complete")):
            continue
        found[meta["label"]] = (manifest.parent, meta)  # later folder names are later recordings
    missing = {"NOISE", *LABELS} - set(found)
    if missing:
        raise ValueError("Need complete trials with raw WAVs for: " + ", ".join(sorted(missing)))
    return found


def read_wavs(folder):
    mics = []
    for mic in range(1, 5):
        with wave.open(str(folder / f"MIC{mic}.wav")) as audio:
            mics.append(np.frombuffer(audio.readframes(audio.getnframes()), "<i2").astype(np.float64) / 32768)
    length = min(len(m) for m in mics)
    return np.stack([m[:length] for m in mics])


def speech_mask(signals, options):
    """Union of per-bus Silero speech (a bus-level mean keeps one channel's sensitivity out of the decision)."""
    mask = np.zeros(signals.shape[1], bool)
    for pair in BUSES:
        mono = signals[[pair[0] - 1, pair[1] - 1]].mean(axis=0)
        # Silero is level sensitive and these recordings are very quiet; peak-normalize for detection only.
        mono = (mono / max(np.percentile(np.abs(mono), 99.9), 1e-6) * .5).clip(-1, 1).astype(np.float32)
        for chunk in get_speech_timestamps(mono, options, sampling_rate=RATE):
            mask[chunk["start"]:chunk["end"]] = True
    return mask


def windows(length):
    return [(start, start + WINDOW) for start in range(0, length - WINDOW + 1, STEP)]


def mic_power(signals, mask, only_speech):
    selected = signals[:, mask] if only_speech else signals
    return np.mean(selected ** 2, axis=1)


def evaluate(folders, gains, noise, floor, options):
    rows = {}
    for label, (folder, meta) in folders.items():
        signals = read_wavs(folder)
        mask = speech_mask(signals, options)
        out = []
        for start, end in windows(signals.shape[1]):
            power = np.mean(signals[:, start:end] ** 2, axis=1)
            fraction = float(mask[start:end].mean())
            out.append((power, fraction))
        rows[label] = (meta, out, float(mask.mean()))
    return rows


def subtract(power, noise):
    # Never remove more than 90 %: impulsive noise can exceed speech power on a quiet microphone.
    return np.maximum(power - noise, .1 * power)


def direction(power, gain, noise):
    adjusted = subtract(power, noise) * gain
    pl, pr = (adjusted[2] + adjusted[3]) / 2, (adjusted[0] + adjusted[1]) / 2
    return 10 * math.log10(pl / pr), max(pl, pr)


def table(rows, gain, noise, floor, use_vad):
    result = []
    for label, (meta, windows_, _) in rows.items():
        for index, (power, fraction) in enumerate(windows_):
            db, level = direction(power, gain, noise)
            active = fraction >= .5 if use_vad else max(power[0:2].mean(), power[2:4].mean()) >= floor * floor
            result.append(dict(trial_id=meta["trial_id"], label=label, d_db=db, active=int(active), index=index))
    return result


def report(name, rows):
    labelled = [r for r in rows if r["label"] in LABELS]
    best, _ = choose_threshold(labelled, [i * .25 for i in range(49)])
    noise = [r for r in rows if r["label"] == "NOISE"]
    stats = {}
    for label in ("NOISE", *LABELS):
        d = np.array([r["d_db"] for r in rows if r["label"] == label and (label == "NOISE" or r["active"])])
        stats[label] = dict(n_active=int(sum(r["active"] for r in rows if r["label"] == label)),
                            median=float(np.median(d)) if len(d) else None,
                            p10=float(np.percentile(d, 10)) if len(d) else None,
                            p90=float(np.percentile(d, 90)) if len(d) else None)
    # LEFT vs RIGHT only: independent of the CENTER trial used for gains.
    lr = [r for r in labelled if r["label"] != "CENTER" and r["active"]]
    cut = np.median([r["d_db"] for r in lr]) if lr else 0
    separation = float(np.mean([(r["d_db"] > cut) == (r["label"] == "LEFT") for r in lr])) if lr else None
    print(f"\n== {name} ==")
    print(f"best threshold {best['threshold_db']:g} dB  macro-F1 {best['macro_f1']:.3f}  accuracy {best['accuracy']:.3f}")
    print(f"noise rows judged active: {stats['NOISE']['n_active']}/{len(noise)}")
    for label in LABELS:
        s = stats[label]
        print(f"  {label:6} active={s['n_active']:2d}  D median {s['median']:+6.2f}  p10 {s['p10']:+6.2f}  p90 {s['p90']:+6.2f}")
    print(f"LEFT-vs-RIGHT separation (median split, active windows): {separation:.3f}")
    return dict(name=name, best=best, stats=stats, lr_separation=separation,
                noise_active=stats["NOISE"]["n_active"], noise_rows=len(noise))


def main(data, output, threshold, min_speech_ms):
    folders = find_trials(data)
    options = VadOptions(threshold=threshold, min_speech_duration_ms=min_speech_ms,
                         min_silence_duration_ms=150, speech_pad_ms=50)
    floor = folders["CENTER"][1]["floor"]
    rows = evaluate(folders, None, None, floor, options)
    print("Speech fraction by trial: " + ", ".join(f"{k}={v[2]:.2f}" for k, v in rows.items()))

    # Gain from CENTER speech windows only, after removing the NOISE-trial floor.
    noise_signals = read_wavs(folders["NOISE"][0])
    # Median window power: robust to the impulsive events that dominate a mean-square estimate.
    noise = np.median([np.mean(noise_signals[:, a:b] ** 2, axis=1) for a, b in windows(noise_signals.shape[1])], axis=0)
    center_signals = read_wavs(folders["CENTER"][0])
    center_power = mic_power(center_signals, speech_mask(center_signals, options), True)
    adjusted = subtract(center_power, noise)
    gain = float(np.exp(np.mean(np.log(adjusted)))) / adjusted  # power gain; geometric mean stays fixed
    print("CENTER speech power per MIC:", " ".join(f"{p:.2e}" for p in center_power))
    print("NOISE power per MIC:         ", " ".join(f"{p:.2e}" for p in noise))
    print("power gain (amplitude gain):  ", " ".join(f"{g:.2f} ({math.sqrt(g):.2f})" for g in gain))

    unit, zero = np.ones(4), np.zeros(4)
    outcomes = [report("A) original energy rule", table(rows, unit, zero, floor, False)),
                report("B) gain-corrected (+noise subtracted)", table(rows, gain, noise, floor, False)),
                report("C) gain-corrected + Silero VAD", table(rows, gain, noise, floor, True))]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "offline_gain_vad.json").write_text(json.dumps(
        {"gain_power": gain.tolist(), "gain_amplitude": np.sqrt(gain).tolist(),
         "noise_power": noise.tolist(), "center_speech_power": center_power.tolist(),
         "vad": {"threshold": threshold, "min_speech_ms": min_speech_ms}, "results": outcomes,
         "caution": "Gain fitted on the CENTER trial; one trial per label, overlapping windows, no validation set."},
        ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"\nSaved {output / 'offline_gain_vad.json'}. Runtime settings were not changed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "data" / "offline_gain_vad")
    parser.add_argument("--vad-threshold", type=float, default=.5)
    parser.add_argument("--min-speech-ms", type=int, default=250)
    args = parser.parse_args()
    main(args.data, args.output, args.vad_threshold, args.min_speech_ms)
