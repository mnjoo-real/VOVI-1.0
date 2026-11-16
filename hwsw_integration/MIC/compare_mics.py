"""Compare four-mic direction with MIC1/3 and MIC2/4 using the same trials."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np

from MIC.calibration import (DIRECTION_FRAME, LABELS, MIC_SIDES, classify,
                             energy_difference, load_trials, center_offset, choose_threshold, score)

MODES = {"ALL": ((3, 4), (1, 2)), "MIC1_3": ((3,), (1,)), "MIC2_4": ((4,), (2,))}


def read_channels(directory, trial_ids=None):
    directions, metadata = load_trials(directory, trial_ids)
    selected = {m["trial_id"] for m in metadata}
    folders = {}
    for manifest in Path(directory).rglob("metadata.json"):
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        tid = meta.get("trial_id")
        if tid in selected:
            if tid in folders:
                raise ValueError(f"Duplicate trial ID: {tid}")
            folders[tid] = manifest.parent
    powers = {}
    groups = defaultdict(list)
    for row in directions:
        groups[row["trial_id"]].append(row)
    mic_rows = []
    for tid, group in groups.items():
        for mic in range(1, 5):
            path = folders[tid] / f"MIC{mic}.csv"
            with path.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            if len(rows) != len(group):
                raise ValueError(f"Microphone/direction row count mismatch: {path}")
            for row, direction in zip(rows, group):
                if any(row.get(key) != direction.get(key) for key in (
                        "trial_id", "elapsed_s", "label", "split", "source", "direction_frame")):
                    raise ValueError(f"Microphone/direction alignment mismatch: {path}")
                if int(row["mic"]) != mic or row.get("wearer_side") != MIC_SIDES[mic - 1]:
                    raise ValueError(f"Microphone identity mismatch: {path}")
                value = float(row["noise_adjusted_power"])
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid microphone power: {path}")
                key = (tid, row["elapsed_s"], mic)
                if key in powers:
                    raise ValueError(f"Duplicate microphone measurement: {path}")
                powers[key] = value
                mic_rows.append(row)
    return directions, metadata, powers, mic_rows


def compare(directory, trial_ids=None, output=None, minimum=0., maximum=12., step=.05):
    directions, metadata, powers, mic_rows = read_channels(directory, trial_ids)
    if not metadata:
        raise ValueError("No compatible complete hardware trials")
    floor = metadata[0]["floor"]
    candidates = [round(minimum + i * step, 6) for i in range(int((maximum - minimum) / step + 1e-9) + 1)]
    report = {"direction_frame": DIRECTION_FRAME, "trial_ids": [m["trial_id"] for m in metadata],
              "floor": floor, "modes": {}, "validation_has_all_classes": False,
              "caution": "Pair/threshold selection uses calibration windows from the same recordings. "
                         "Independent validation is required before choosing microphones. "
                         "Raw PCM is before PC gain/noise calibration; energy comparisons use calibrated powers."}
    traces, scores = [], []
    for name, (left_mics, right_mics) in MODES.items():
        rows = []
        for direction in directions:
            def power(mics):
                return sum(powers[(direction["trial_id"], direction["elapsed_s"], mic)] for mic in mics) / len(mics)
            pl, pr = power(left_mics), power(right_mics)
            db = energy_difference(pl, pr)
            active = int(max(pl, pr) >= floor * floor)
            row = dict(direction, pl=pl, pr=pr, d_db=db, active=active)
            rows.append(row)
            traces.append({"mode": name, **{k: row[k] for k in ("trial_id", "elapsed_s", "label", "split")},
                           "pl": pl, "pr": pr, "d_db": db, "active": active,
                           "prediction_3db": classify(db, 3) if active else "UNKNOWN"})
        calibration = [r for r in rows if r["split"] == "calibration" and r["label"] in LABELS]
        validation = [r for r in rows if r["split"] == "validation" and r["label"] in LABELS]
        noise = [r for r in rows if r["label"] == "NOISE"]
        offset = round(center_offset(calibration), 2)  # each pair has its own CENTER asymmetry
        best, grid = choose_threshold(calibration, candidates, offset)
        report["modes"][name] = {"left_mics": list(left_mics), "right_mics": list(right_mics),
                                 "baseline_3db": score(calibration, 3), "candidate": best,
                                 "without_offset": choose_threshold(calibration, candidates)[0],
                                 "validation": score(validation, best["threshold_db"], offset) if validation else None,
                                 "noise_active_fraction": sum(int(r["active"]) for r in noise) / len(noise) if noise else None}
        report["validation_has_all_classes"] = set(LABELS) <= {r["label"] for r in validation}
        scores.extend(dict(mode=name, **r) for r in grid)
    output = Path(output) if output is not None else Path(directory) / "mic_comparison"
    output.mkdir(parents=True, exist_ok=True)
    (output / "mic_comparison_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    def write_csv(name, columns, data):
        with (output / name).open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(data)

    write_csv("direction_comparison.csv", list(traces[0]), traces)
    write_csv("mic_pair_threshold_scores.csv", ["mode", "offset_db", "threshold_db", "macro_f1", "balanced_accuracy",
                                                "accuracy", "rows", "trials"], scores)
    diagnostics = []
    grouped = defaultdict(list)
    for row in mic_rows:
        grouped[(row["split"], row["label"], int(row["mic"]))].append(row)
    for (split, label, mic), rows in sorted(grouped.items()):
        diagnostics.append({"split": split, "label": label, "mic": mic, "wearer_side": MIC_SIDES[mic - 1],
                            "rows": len(rows), "median_rms": float(np.median([float(r["rms"]) for r in rows])),
                            "median_raw_power": float(np.median([float(r["raw_power"]) for r in rows])),
                            "max_peak": max(float(r["peak"]) for r in rows),
                            "mean_clip_fraction": float(np.mean([float(r["clip_fraction"]) for r in rows]))})
    write_csv("mic_level_summary.csv", list(diagnostics[0]), diagnostics)
    for name, result in report["modes"].items():
        best = result["candidate"]
        print(f"{name}: 3dB accuracy={result['baseline_3db']['accuracy']:.3f}; "
              f"offset {best['offset_db']:+g}dB, threshold +/-{best['threshold_db']:g}dB, "
              f"macro-F1={best['macro_f1']:.3f}, accuracy={best['accuracy']:.3f} "
              f"(without offset {result['without_offset']['accuracy']:.3f})")
    print(f"Reports: {output.resolve()}. Microphones and runtime thresholds were not changed.")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--trial-id", action="append")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        compare(args.data, args.trial_id, args.output)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Cannot compare microphones: {exc}\n")
