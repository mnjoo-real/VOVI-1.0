"""CSV recording and threshold scoring; no physical measurements generated here."""
from __future__ import annotations

from contextlib import ExitStack
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import uuid
import sys
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "CPU"))
from pc.direction import (DIRECTION_FRAME, MIC_SIDES, LEFT_MICS, RIGHT_MICS,
                          classify, energy_difference, group_powers)

LABELS = ("LEFT", "CENTER", "RIGHT")


class TrialFiles:
    def __init__(self, directory, metadata):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.trial_id = f"{stamp}_{metadata['label'].lower()}_{uuid.uuid4().hex[:6]}"
        self.path = Path(directory) / self.trial_id
        self.path.mkdir(parents=True, exist_ok=False)
        self.metadata = dict(metadata, direction_frame=DIRECTION_FRAME,
                             left_mics=list(LEFT_MICS), right_mics=list(RIGHT_MICS),
                             trial_id=self.trial_id, status="recording", rows=0,
                             started_utc=datetime.now(timezone.utc).isoformat())
        self.stack = ExitStack()
        self.writers = []
        self.handles = []
        common = ["trial_id", "timestamp_utc", "elapsed_s", "label", "split", "source", "direction_frame"]
        try:
            for mic in range(4):
                self.writers.append(self.open_csv(f"MIC{mic + 1}.csv", common + [
                    "mic", "wearer_side", "raw_power", "gain_power", "noise_adjusted_power", "rms",
                    "peak", "clip_fraction", "window_packets", "last_sequence", "last_sample_exclusive"]))
            self.direction_writer = self.open_csv("direction.csv", common + [
                "pl", "pr", "d_db", "active", "prediction", "threshold_db",
                "group0_sample_exclusive", "group1_sample_exclusive"])
            self.save_metadata()
        except BaseException:
            self.stack.close()
            raise

    def open_csv(self, name, columns):
        handle = self.stack.enter_context((self.path / name).open("w", newline="", encoding="utf-8-sig"))
        self.handles.append(handle)
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        return writer

    def save_metadata(self):
        (self.path / "metadata.json").write_text(
            json.dumps(self.metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    def write(self, elapsed, measurements, ends, sequences, threshold, floor, offset=0.0):
        common = {key: self.metadata[key] for key in ("label", "split", "source", "direction_frame")}
        common.update(trial_id=self.trial_id, timestamp_utc=datetime.now(timezone.utc).isoformat(),
                      elapsed_s=f"{elapsed:.6f}")
        for mic, (writer, values) in enumerate(zip(self.writers, measurements)):
            writer.writerow(dict(common, mic=mic + 1, wearer_side=MIC_SIDES[mic], **values,
                                 last_sequence=sequences[mic // 2],
                                 last_sample_exclusive=ends[mic // 2]))
        powers = [m["noise_adjusted_power"] for m in measurements]
        pl, pr = group_powers(powers)
        db = energy_difference(pl, pr)
        active = max(pl, pr) >= floor * floor
        prediction = classify(db, threshold, offset) if active else "UNKNOWN"
        self.direction_writer.writerow(dict(common, pl=pl, pr=pr, d_db=db,
                                           active=int(active), prediction=prediction,
                                           threshold_db=threshold,
                                           group0_sample_exclusive=ends[0], group1_sample_exclusive=ends[1]))
        self.metadata["rows"] += 1
        for handle in self.handles:
            handle.flush()
        return db, prediction

    def close(self, status, error=None):
        self.metadata.update(status=status, ended_utc=datetime.now(timezone.utc).isoformat())
        if error:
            self.metadata["error"] = str(error)
        try:
            self.save_metadata()
        finally:
            self.stack.close()


def center_offset(rows):
    """Median D of active CENTER windows: the asymmetry to centre LEFT/RIGHT thresholds on."""
    values = [float(row["d_db"]) for row in rows if row["label"] == "CENTER" and int(row["active"])]
    if not values:
        raise ValueError("Need active CENTER calibration windows to estimate the offset")
    values.sort()
    middle = len(values) // 2
    return values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2


def score(rows, threshold, offset=0.0):
    confusion = {label: {prediction: 0 for prediction in LABELS + ("UNKNOWN",)} for label in LABELS}
    for row in rows:
        label = row["label"]
        prediction = classify(float(row["d_db"]), threshold, offset) if int(row["active"]) else "UNKNOWN"
        confusion[label][prediction] += 1
    f1s, recalls = [], []
    for label in LABELS:
        tp = confusion[label][label]
        fn = sum(confusion[label].values()) - tp
        fp = sum(confusion[other][label] for other in LABELS if other != label)
        f1s.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0)
        recalls.append(tp / (tp + fn) if tp + fn else 0)
    total = sum(sum(c.values()) for c in confusion.values())
    return {"threshold_db": threshold, "offset_db": offset, "macro_f1": sum(f1s) / 3,
            "balanced_accuracy": sum(recalls) / 3,
            "accuracy": sum(confusion[label][label] for label in LABELS) / total if total else 0,
            "rows": total, "trials": len({row["trial_id"] for row in rows}), "confusion": confusion}


def choose_threshold(rows, candidates, offset=0.0):
    missing = set(LABELS) - {row["label"] for row in rows}
    if missing:
        raise ValueError("Need calibration trials for: " + ", ".join(sorted(missing)))
    # Include quiet speech as UNKNOWN errors; never improve scores by discarding it.
    results = [score(rows, threshold, offset) for threshold in candidates]
    if not results:
        raise ValueError("No threshold candidates")
    best = max(results, key=lambda result: (result["macro_f1"], result["balanced_accuracy"],
                                            -result["threshold_db"]))
    return best, results


def load_trials(directory, trial_ids=None):
    rows, metadata, signatures = [], [], set()
    selected = set(trial_ids) if trial_ids is not None else None
    for manifest in sorted(Path(directory).rglob("metadata.json")):
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        if selected is not None and meta.get("trial_id") not in selected:
            continue
        if meta.get("status") != "complete" or meta.get("source") != "hardware":
            continue
        if meta.get("direction_frame") != DIRECTION_FRAME:
            warnings.warn(f"Skipping old/unknown direction frame: {manifest.parent.name}. "
                          "Keep original labels; record new wearer-relative trials.", stacklevel=2)
            continue
        if meta.get("left_mics") != list(LEFT_MICS) or meta.get("right_mics") != list(RIGHT_MICS):
            raise ValueError(f"Microphone mapping mismatch: {manifest.parent}")
        signature = json.dumps({**{key: meta[key] for key in ("gains", "noise_power", "floor")},
                                "highpass_hz": meta.get("highpass_hz", 0)}, sort_keys=True)
        signatures.add(signature)
        metadata.append(meta)
        with (manifest.parent / "direction.csv").open(encoding="utf-8-sig", newline="") as handle:
            trial_rows = list(csv.DictReader(handle))
        if any(row["trial_id"] != meta["trial_id"] or row["label"] != meta["label"]
               or row["source"] != "hardware" or row["split"] != meta["split"]
               or row.get("direction_frame") != DIRECTION_FRAME for row in trial_rows):
            raise ValueError(f"CSV metadata mismatch: {manifest.parent}")
        rows.extend(trial_rows)
    if len(signatures) > 1:
        raise ValueError("Gains, noise calibration or floor differ between trials; analyze separate data folders")
    if selected is not None:
        missing = selected - {meta["trial_id"] for meta in metadata}
        if missing:
            raise ValueError("Requested trials are missing, incomplete or incompatible: " + ", ".join(sorted(missing)))
    return rows, metadata
