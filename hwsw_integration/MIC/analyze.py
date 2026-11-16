"""Choose a symmetric threshold on calibration trials; report separate validation results."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from MIC.calibration import DIRECTION_FRAME, LABELS, center_offset, choose_threshold, load_trials, score


def analyze(directory, minimum, maximum, step, trial_ids=None, output=None, offset="auto"):
    rows, metadata = load_trials(directory, trial_ids)
    calibration = [row for row in rows if row["split"] == "calibration" and row["label"] in LABELS]
    validation = [row for row in rows if row["split"] == "validation" and row["label"] in LABELS]
    candidates = [round(minimum + i * step, 6) for i in range(int((maximum - minimum) / step + 1e-9) + 1)]
    # Offset = D of the CENTER source (mic sensitivity/fit asymmetry); thresholds are symmetric around it.
    offset = round(center_offset(calibration), 2) if offset == "auto" else float(offset)
    best, results = choose_threshold(calibration, candidates, offset)
    symmetric, _ = choose_threshold(calibration, candidates, 0.0)
    noise = [row for row in rows if row["label"] == "NOISE"]
    report = {"direction_frame": DIRECTION_FRAME, "left_mics": [3, 4], "right_mics": [1, 2],
              "candidate_offset_db": offset, "candidate_threshold_db": best["threshold_db"], "calibration": best,
              "without_offset": symmetric,
              "baseline_3db": score(calibration, 3),
              "direction_summary": {label: {
                  "rows": sum(row["label"] == label for row in calibration),
                  "d_db_5th_median_95th": np.percentile(
                      [float(row["d_db"]) for row in calibration if row["label"] == label], [5, 50, 95]).tolist()
              } for label in LABELS},
              "validation": score(validation, best["threshold_db"], offset) if validation else None,
              "validation_has_all_classes": set(LABELS) <= {row["label"] for row in validation},
              "trial_ids": [m["trial_id"] for m in metadata],
              "noise_rows": len(noise),
              "noise_active_fraction": sum(int(row["active"]) for row in noise) / len(noise) if noise else None,
              "settings": {k: metadata[0].get(k) for k in ("gains", "noise_power", "floor", "highpass_hz")},
              "caution": "Scores describe windows, not independent repetitions. The offset is estimated "
                         "from the same CENTER calibration windows, so calibration scores are optimistic. "
                         "Use separate complete validation trials at multiple distances/noise conditions. "
                         "Threshold does not identify which sound source is speaking."}
    output = Path(output) if output is not None else Path(directory)
    output.mkdir(parents=True, exist_ok=True)
    (output / "threshold_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output / "threshold_scores.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        columns = ["offset_db", "threshold_db", "macro_f1", "balanced_accuracy", "accuracy", "rows", "trials"]
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    print(f"CENTER offset {offset:+g} dB, threshold +/-{best['threshold_db']:g} dB: calibration "
          f"macro-F1={best['macro_f1']:.3f}, accuracy={best['accuracy']:.3f}, trials={best['trials']}")
    print(f"(without offset: best +/-{symmetric['threshold_db']:g} dB, macro-F1={symmetric['macro_f1']:.3f}, "
          f"accuracy={symmetric['accuracy']:.3f})")
    print("Validation: " + (f"macro-F1={report['validation']['macro_f1']:.3f}"
                            if validation else "not recorded yet"))
    print(f"Reports saved to {output.resolve()}; runtime options: "
          f"--direction-offset-db {offset:g} --direction-db {best['threshold_db']:g}")
    return report


if __name__ == "__main__":
    import math
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--min-db", type=float, default=0)
    parser.add_argument("--max-db", type=float, default=12)
    parser.add_argument("--step-db", type=float, default=.05)
    parser.add_argument("--trial-id", action="append",
                        help="include only this completed trial; repeat to select a controlled experiment set")
    parser.add_argument("--output", type=Path, help="report folder; defaults to --data")
    parser.add_argument("--offset-db", default="auto",
                        help="'auto' (default) = median D of CENTER calibration windows; or a number, 0 = symmetric")
    args = parser.parse_args()
    if args.offset_db != "auto":
        try:
            args.offset_db = float(args.offset_db)
        except ValueError:
            parser.error("--offset-db must be 'auto' or a number")
    if (not all(math.isfinite(v) for v in (args.min_db, args.max_db, args.step_db))
            or args.min_db < 0 or args.max_db < args.min_db or args.step_db <= 0
            or (args.max_db - args.min_db) / args.step_db > 10000):
        parser.error("require finite 0 <= min <= max, step > 0 and at most 10001 candidates")
    try:
        analyze(args.data, args.min_db, args.max_db, args.step_db, args.trial_id, args.output, args.offset_db)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Cannot analyze: {exc}\n")
