"""Build a speaker's SER profile from their recordings (D0_embedding).

Neutral readings (STT/speakers/<name>/*.wav, from STT/ahn_calibrate.py) give per-emotion thresholds:
the emotion's highest D0 probability on plain sentences + a margin (at least a floor).
Acted readings (STT/speakers/<name>/<emotion>/*.wav, from ahn_calibrate.py --emotion <emotion>) add a
personal model: a regularized linear classifier on D0's 64-d emotion features. Leave-one-out accuracy
of plain D0, the thresholds and the personal model is printed; the personal model is used only when
it beats the thresholds. Result goes under "ser" in STT/speakers/<name>.json, used by
0_RUN `--local-ser d0 --ser-speaker <name>`.

    .venv\\Scripts\\python.exe SER\\ser_speaker_profile.py --name minjoo
"""
import argparse
import json
from pathlib import Path
import sys
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "CPU"), str(ROOT / "SER" / "SenseVoiceSmall")]
import ser_oled1  # noqa: E402

EMOTIONS = ["angry", "happiness", "sadness", "fear", "surprise", "disgust"]


def read(path):
    with wave.open(str(path)) as audio:
        return np.frombuffer(audio.readframes(audio.getnframes()), "<i2").astype(np.float32) / 32768


def gate(probs, min_probability, min_margin):
    """Same rule as ser_oled1.PersonalSER.predict: a label only if confident and ahead of the runner-up."""
    ranked = sorted(probs.items(), key=lambda kv: -kv[1])
    (best, top), (_, second) = ranked[0], ranked[1]
    return best if top >= min_probability and top - second >= min_margin else None


def fit_personal(features, labels, c):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(features)
    model = LogisticRegression(C=c, max_iter=5000, class_weight="balanced").fit(scaler.transform(features), labels)
    return scaler, model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--margin", type=float, default=ser_oled1.SER_MARGIN)
    parser.add_argument("--floor", type=float, default=ser_oled1.SER_FLOOR, help="lowest per-emotion threshold")
    parser.add_argument("--c", type=float, default=0.01,
                        help="personal model regularization (smaller = simpler; 0.01 was best in leave-one-out "
                             "on minjoo, 40 readings: 0.60 vs 0.38 at 0.1 with min-probability 0.5)")
    parser.add_argument("--min-margin", type=float, default=0.0,
                        help="personal model: top-1 minus top-2 probability needed to change the emoji")
    parser.add_argument("--min-probability", type=float, default=0.2,
                        help="personal model: below this the emoji is left unchanged")
    parser.add_argument("--emotions", default=",".join(EMOTIONS),
                        help="comma-separated emotions the personal model may output besides neutral; others are "
                             "left out of training and never shown (minjoo 2026-10-24: angry,happiness,sadness -> "
                             "leave-one-out 0.80 vs 0.58 with all seven)")
    args = parser.parse_args()
    emotions = [e.strip() for e in args.emotions.split(",") if e.strip()]
    if not set(emotions) <= set(EMOTIONS):
        parser.error(f"--emotions must be from {','.join(EMOTIONS)}")
    folder = ser_oled1.SPEAKER_DIR / args.name.lower()
    profile_path = ser_oled1.SPEAKER_DIR / f"{args.name.lower()}.json"
    clips = [("neutral", f) for f in sorted(folder.glob("*.wav"))]
    clips += [("neutral", f) for f in sorted((folder / "neutral").glob("*.wav"))]  # script lines (SER only)
    clips += [(e, f) for e in emotions for f in sorted((folder / e).glob("*.wav"))]
    if not any(label == "neutral" for label, _ in clips):
        sys.exit(f"no neutral readings in {folder}; record them with STT/ahn_calibrate.py --name {args.name}")

    model = ser_oled1.LocalD0()
    scores, features, labels, plain, per_reading = [], [], [], [], []
    for label, file in clips:
        result, _ = model.analyze(read(file))
        if result.get("status") == "unavailable":
            print(f"skip {file.relative_to(folder)}: {result.get('reason')}")
            continue
        scores.append(result["scores"])
        features.append(model.last_features.copy())
        labels.append(label)
        plain.append(result.get("label"))
        per_reading.append({"audio": str(file.relative_to(folder)).replace("\\", "/"), "label": label,
                            "d0_label": result.get("label"),
                            "scores": {k: round(v, 4) for k, v in result["scores"].items()}})
    labels_np = np.array(labels)
    neutral_scores = [s for s, lab in zip(scores, labels) if lab == "neutral"]
    ser = ser_oled1.build_ser_speaker(neutral_scores, args.margin, args.floor)
    ser["per_reading"] = per_reading
    counts = {lab: int((labels_np == lab).sum()) for lab in dict.fromkeys(labels)}
    print("readings:", counts)

    # Leave-one-out comparison. The thresholds are rebuilt without the held-out reading too.
    def as_label(value):
        return value or "neutral"  # "no change" counts as neutral for scoring
    hits = {"plain D0": 0, "neutral thresholds": 0, "personal model": 0}
    personal_ok = len(counts) >= 2 and min(counts.values()) >= 3
    fold_probs = []  # held-out personal-model probabilities, for the gate table below
    for i in range(len(labels)):
        rest = [j for j in range(len(labels)) if j != i]
        hits["plain D0"] += as_label(plain[i]) == labels[i]
        rest_neutral = [scores[j] for j in rest if labels[j] == "neutral"]
        thresholds = ser_oled1.build_ser_speaker(rest_neutral, args.margin, args.floor)["thresholds"]
        hits["neutral thresholds"] += as_label(ser_oled1.speaker_label(scores[i], thresholds)) == labels[i]
        if personal_ok:
            scaler, clf = fit_personal(np.array([features[j] for j in rest]), labels_np[rest], args.c)
            probs = clf.predict_proba(scaler.transform(features[i][None]))[0]
            fold_probs.append(dict(zip(clf.classes_, probs)))
            hits["personal model"] += as_label(gate(fold_probs[-1], args.min_probability, args.min_margin)) == labels[i]
    n = len(labels)
    if personal_ok:
        print("personal model gate (leave-one-out): min_probability / min_margin -> accuracy, neutral shown as emotion,"
              " most common prediction")
        for p in (0.15, 0.2):
            for m in (0.0, 0.02, 0.04, 0.06):
                guesses = [gate(fp, p, m) for fp in fold_probs]
                acc = sum(as_label(g) == t for g, t in zip(guesses, labels)) / n
                false = sum(1 for g, t in zip(guesses, labels) if t == "neutral" and g not in (None, "neutral"))
                common = max(set(guesses), key=lambda g: guesses.count(g))
                print(f"   {p:.2f} / {m:.2f} -> {acc:.2f}, {false}/{counts['neutral']}, {common or 'no change'} "
                      f"{guesses.count(common)}/{n}")
    for name, value in hits.items():
        if name != "personal model" or personal_ok:
            print(f"leave-one-out accuracy, {name}: {value}/{n} = {value / n:.2f}")

    if personal_ok and hits["personal model"] > hits["neutral thresholds"]:
        scaler, clf = fit_personal(np.array(features), labels_np, args.c)
        ser["personal"] = {"classes": [str(c) for c in clf.classes_], "mean": scaler.mean_.tolist(),
                           "scale": scaler.scale_.tolist(), "coef": clf.coef_.tolist(),
                           "intercept": clf.intercept_.tolist(), "min_probability": args.min_probability,
                           "min_margin": args.min_margin,
                           "c": args.c, "samples": n, "loo_accuracy": hits["personal model"] / n,
                           "features": "D0 head hidden layer (64-d, tanh)"}
        print("-> using the personal model at runtime")
    elif personal_ok:
        print("-> personal model did not beat the neutral thresholds; keeping the thresholds")
    else:
        print("-> thresholds only (record acted emotions with ahn_calibrate.py --emotion <emotion> for a personal model)")
    ser["loo_accuracy"] = {k: v / n for k, v in hits.items() if k != "personal model" or personal_ok}
    profile = json.loads(profile_path.read_text(encoding="utf-8")) if profile_path.exists() else {"speaker": args.name}
    profile["ser"] = ser
    profile_path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {profile_path}")


if __name__ == "__main__":
    main()
