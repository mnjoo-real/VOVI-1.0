"""Offline per-distance comparison of microphone combinations from saved raw WAVs.

Gain comes from the reference-distance CENTER speech, so distance-invariance of the correction is tested.
Noise power comes from the NOISE trial at the same distance. Silero VAD selects speech windows.
Nothing in recording, runtime thresholds or firmware is changed.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np
from faster_whisper.vad import VadOptions

from MIC.calibration import DIRECTION_FRAME, LABELS, choose_threshold
from MIC.offline_gain_vad import STEP, WINDOW, read_wavs, speech_mask, subtract, windows

# name: (right-side mics, left-side mics); wearer frame MIC1/2 = RIGHT, MIC3/4 = LEFT.
COMBOS = {"ALL": ((1, 2), (3, 4)), "MIC1_3": ((1,), (3,)), "MIC2_4": ((2,), (4,)),
          "MIC1_4": ((1,), (4,)), "MIC2_3": ((2,), (3,))}


def load(directory):
    trials = defaultdict(dict)  # distance -> label -> (folder, meta); later folder wins
    for manifest in sorted(Path(directory).rglob("metadata.json")):
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        if (meta.get("status") != "complete" or meta.get("source") != "hardware"
                or meta.get("direction_frame") != DIRECTION_FRAME or not meta.get("raw_capture_complete")):
            continue
        trials[meta["distance_m"]][meta["label"]] = (manifest.parent, meta)
    return trials


BAND = None  # (low_hz, high_hz) set from --band; applied before VAD and power


def bandpass(signals, band):
    """Zero-phase FFT band-pass; offline only."""
    spectrum = np.fft.rfft(signals, axis=1)
    freqs = np.fft.rfftfreq(signals.shape[1], 1 / 16000)
    spectrum[:, (freqs < band[0]) | (freqs > band[1])] = 0
    return np.fft.irfft(spectrum, n=signals.shape[1], axis=1)


def analyse_trial(folder, options):
    signals = read_wavs(folder)
    if BAND:
        signals = bandpass(signals, BAND)
    mask = speech_mask(signals, options)
    power, fraction = [], []
    for start, end in windows(signals.shape[1]):
        power.append(np.mean(signals[:, start:end] ** 2, axis=1))
        fraction.append(float(mask[start:end].mean()))
    return np.array(power), np.array(fraction), signals, mask


def side_db(power, gain, noise, combo):
    right, left = combo
    adjusted = subtract(power, noise) * gain
    pl = adjusted[:, [m - 1 for m in left]].mean(axis=1)
    pr = adjusted[:, [m - 1 for m in right]].mean(axis=1)
    return 10 * np.log10(pl / pr)


def effect_size(left, right):
    spread = math.sqrt((np.var(left) + np.var(right)) / 2)
    return (np.mean(left) - np.mean(right)) / spread if spread else float("nan")


def main(data, output, reference, threshold):
    trials = load(data)
    if reference not in trials or any(l not in trials[reference] for l in ("CENTER", "NOISE")):
        raise ValueError(f"Reference distance {reference} needs complete NOISE and CENTER trials")
    options = VadOptions(threshold=threshold, min_speech_duration_ms=250,
                         min_silence_duration_ms=150, speech_pad_ms=50)
    analysed = {}
    for distance, by_label in sorted(trials.items()):
        for label in ("NOISE", *LABELS):
            if label in by_label:
                analysed[(distance, label)] = analyse_trial(by_label[label][0], options)

    noise_by_distance = {d: np.median(analysed[(d, "NOISE")][0], axis=0) for d in trials if (d, "NOISE") in analysed}
    ref_power, _, ref_signals, ref_mask = analysed[(reference, "CENTER")]
    speech_power = np.mean(ref_signals[:, ref_mask] ** 2, axis=1)
    adjusted = subtract(speech_power, noise_by_distance[reference])
    gain = float(np.exp(np.mean(np.log(adjusted)))) / adjusted
    print(f"Reference distance {reference} m; amplitude gains MIC1-4: "
          + " ".join(f"{math.sqrt(g):.2f}" for g in gain))

    results, rows_by_combo = {}, defaultdict(list)
    for name, combo in COMBOS.items():
        for gain_label, g in (("raw", np.ones(4)), ("gain", gain)):
            for distance in sorted(trials):
                db = {}
                for label in LABELS:
                    if (distance, label) not in analysed:
                        continue
                    power, fraction, _, _ = analysed[(distance, label)]
                    keep = fraction >= .5
                    noise = noise_by_distance.get(distance, np.zeros(4)) if gain_label == "gain" else np.zeros(4)
                    db[label] = side_db(power, g, noise, combo)[keep]
                    for value in db[label]:
                        rows_by_combo[(name, gain_label)].append(
                            dict(trial_id=f"{distance}-{label}", label=label, d_db=float(value), active=1, distance=distance))
                if {"LEFT", "RIGHT"} <= set(db):
                    d_lr = db["LEFT"], db["RIGHT"]
                    sign = (np.mean(d_lr[0] > 0) + np.mean(d_lr[1] < 0)) / 2
                    results[(name, gain_label, distance)] = dict(
                        sign_accuracy=float(sign), effect_size=float(effect_size(*d_lr)),
                        median={k: float(np.median(v)) for k, v in db.items()},
                        n={k: int(len(v)) for k, v in db.items()})

    print("\nLEFT vs RIGHT (speech windows only). sign = share with D>0 for LEFT and D<0 for RIGHT;")
    print("effect = (mean D_LEFT - mean D_RIGHT) / pooled SD, higher separates better regardless of offset.\n")
    header = f"{'combo':7} {'gain':5} " + " ".join(f"{d:>5g}m sign/eff" for d in sorted(trials))
    print(header)
    for name in COMBOS:
        for gain_label in ("raw", "gain"):
            cells = []
            for distance in sorted(trials):
                r = results.get((name, gain_label, distance))
                cells.append(f"{r['sign_accuracy']:.2f}/{r['effect_size']:+.2f}".rjust(15) if r else " " * 15)
            print(f"{name:7} {gain_label:5} " + " ".join(cells))

    print("\n3-class macro-F1 with one threshold shared by all distances (gain-corrected):")
    summary = {}
    for name in COMBOS:
        rows = rows_by_combo[(name, "gain")]
        best, _ = choose_threshold(rows, [i * .25 for i in range(49)])
        summary[name] = dict(threshold_db=best["threshold_db"], macro_f1=best["macro_f1"], accuracy=best["accuracy"])
        print(f"  {name:7} threshold {best['threshold_db']:4.2f} dB  macro-F1 {best['macro_f1']:.3f}  accuracy {best['accuracy']:.3f}")

    print("\nNoise at each distance (median window power per MIC, x1e-5) and speech windows kept:")
    for d in sorted(trials):
        if (d, "NOISE") in analysed:
            fraction = analysed[(d, "NOISE")][1]
            print(f"  {d:>4g} m noise " + " ".join(f"{p * 1e5:7.1f}" for p in noise_by_distance[d])
                  + f" | NOISE flagged as speech {np.mean(fraction >= .5):.2f}")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "offline_distance.json").write_text(json.dumps(
        {"reference_distance_m": reference, "gain_amplitude": np.sqrt(gain).tolist(),
         "per_distance": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in results.items()}, "shared_threshold": summary,
         "caution": "One set per distance; overlapping windows; gain and shared threshold fitted on these recordings."},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {output / 'offline_distance.json'}. Runtime settings were not changed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data" / "15sec")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "data" / "15sec_analysis")
    parser.add_argument("--reference-distance", type=float, default=1.0)
    parser.add_argument("--vad-threshold", type=float, default=.5)
    parser.add_argument("--band", type=float, nargs=2, metavar=("LOW_HZ", "HIGH_HZ"),
                        help="band-pass applied before VAD and energy, e.g. --band 300 3400")
    args = parser.parse_args()
    BAND = tuple(args.band) if args.band else None
    main(args.data, args.output, args.reference_distance, args.vad_threshold)
