"""Build a noise profile (silence floor + per-mic noise power) from a NOISE recording.

Record about 15 s of the room with nobody speaking, then:
    MIC\\run.cmd noise_profile --data MIC\\data\\15sec_hp
and pass the written noise_profile.json to `record --noise-profile` and 0_RUN `--noise-profile`.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "CPU"))
from pc import noise_profile  # noqa: E402


def find_noise_trial(data):
    trials = []
    for manifest in Path(data).rglob("metadata.json"):
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        if meta.get("label") == "NOISE" and meta.get("status") == "complete":
            trials.append((manifest.parent.name, manifest.parent))
    if not trials:
        raise ValueError(f"No complete NOISE trial under {data}")
    return max(trials)[1]  # trial IDs start with a UTC timestamp: newest last


def window_powers(trial):
    columns = []
    for mic in range(1, 5):
        with (trial / f"MIC{mic}.csv").open(encoding="utf-8-sig", newline="") as handle:
            # gain_power = gain-applied, high-passed mean square before noise subtraction
            columns.append([float(row["gain_power"]) for row in csv.DictReader(handle)])
    if len({len(c) for c in columns}) != 1:
        raise ValueError(f"Microphone CSV row counts differ in {trial}")
    return list(zip(*columns))


def main(trial, output, multiplier):
    meta = json.loads((trial / "metadata.json").read_text(encoding="utf-8"))
    if meta.get("label") != "NOISE" or meta.get("status") != "complete":
        raise ValueError(f"{trial} is not a complete NOISE trial")
    if not meta.get("highpass_hz"):
        raise ValueError("This NOISE trial was recorded without the high-pass; record it again with "
                         "the current record.py (default --highpass 150)")
    if any(meta.get("noise_power", [0] * 4)):
        print("Note: the NOISE trial used a noise_power; the profile is built from gain_power (before it).")
    profile = noise_profile.build(window_powers(trial), multiplier)
    profile.update(highpass_hz=meta["highpass_hz"], gains=meta["gains"], source_trial=meta["trial_id"],
                   distance_m=meta.get("distance_m"), note=meta.get("note", ""),
                   created_utc=datetime.now(timezone.utc).isoformat())
    output = Path(output) if output else trial.parent / "noise_profile.json"
    output.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Noise profile from {meta['trial_id']} ({profile['windows']} windows):")
    print("  noise_power MIC1-4: " + " ".join(f"{p:.3e}" for p in profile["noise_power"]))
    print("  floor (silence threshold, RMS) by microphone combination: "
          + "  ".join(f"{k}={v:.5f}" for k, v in profile["floors"].items())
          + f"  (= {multiplier:g} x residual noise RMS p95)")
    print(f"Saved {output}. Use it with: record --noise-profile \"{output}\" (and 0_RUN --noise-profile).")
    return profile


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--trial", type=Path, help="NOISE trial folder")
    source.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data",
                        help="use the newest complete NOISE trial under this folder")
    parser.add_argument("--output", type=Path, help="default: noise_profile.json next to the trial folder")
    parser.add_argument("--multiplier", type=float, default=noise_profile.MULTIPLIER,
                        help="floor = multiplier x residual noise RMS (95th percentile)")
    args = parser.parse_args()
    try:
        main(args.trial or find_noise_trial(args.data), args.output, args.multiplier)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Cannot build noise profile: {exc}\n")
