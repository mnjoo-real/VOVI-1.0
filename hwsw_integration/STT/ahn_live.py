"""Shared Ahn speech-style settings for the live captions (RTZR, SenseVoice, Colab paths).

Ahn/ is used unmodified; only its LiveConfig quantiles and the between-utterance gap are set here.
Ahn's defaults (extension 0.95, emphasis 0.90) are engineering defaults, not validated values; on
35 Korean emotion clips (VOVI/audio) they put "!" on 0.8 % of words and "~" on 6.1 %, and the
silence between utterances put "…" in front of almost every caption. The defaults below gave
"~" 8.6 %, "!" 7.6 %, "…" 4.6 % (pauses inside an utterance only).
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Ahn import AhnStyler  # noqa: E402
from Ahn.config import LiveConfig  # noqa: E402

EXTENSION_Q, EMPHASIS_Q, PAUSE_Q = 0.85, 0.75, 0.90
SPEAKER_DIR = Path(__file__).resolve().parent / "speakers"
# Speaker profiles hold only neutral read speech, so marks mean "beyond this speaker's plain
# delivery": start stricter than the session-history defaults above (tune after testing).
# First live test of the "minjoo" profile (read sentences, 0.90/0.85): "~" 17 and "…" 9 in 14 captions,
# "!" 0 -> extension stricter, emphasis looser, plus an absolute minimum pause (MIN_PAUSE_S).
SPEAKER_EXTENSION_Q, SPEAKER_EMPHASIS_Q, SPEAKER_PAUSE_Q = 0.95, 0.75, 0.90
# Read speech has very short word gaps (minjoo: median 0.06 s, q90 0.08 s), so the quantile alone turned
# ordinary conversational gaps into "…". Ahn's offline path uses a fixed ~0.46 s pause.
MIN_PAUSE_S = 0.35
HISTORY_KEYS = ("pitch", "rms", "duration", "gap")


def add_args(p):
    """Register the --ahn-* options once (0_RUN and an engine may both call this)."""
    if any(action.dest == "ahn_extension_q" for action in p._actions):
        return
    p.add_argument("--ahn-extension-q", type=float, default=EXTENSION_Q,
                   help="'~' when a syllable is longer than this quantile of the speaker's history "
                        "(lower = more often; Ahn default 0.95)")
    p.add_argument("--ahn-emphasis-q", type=float, default=EMPHASIS_Q,
                   help="'!' when a word's pitch AND loudness both exceed this quantile (Ahn default 0.90)")
    p.add_argument("--ahn-pause-q", type=float, default=PAUSE_Q, help="'…' gap quantile (Ahn default 0.90)")
    p.add_argument("--ahn-utterance-pause", action="store_true",
                   help="also count the silence between utterances as a pause (puts '…' before most captions)")
    p.add_argument("--ahn-min-pause", type=float, default=MIN_PAUSE_S,
                   help="'…' only when the gap is also at least this long in seconds (0 = quantile only)")
    p.add_argument("--ahn-speaker", help="speaker profile from STT/ahn_calibrate.py (e.g. minjoo): neutral "
                                         "baseline + its own quantiles; no warm-up")
    p.add_argument("--ahn-speaker-adapt", action="store_true",
                   help="with --ahn-speaker, let live speech keep adding to the baseline (default: frozen)")


def profile_path(name: str) -> Path:
    return SPEAKER_DIR / f"{name.lower()}.json"


def save_profile(name: str, styler: AhnStyler, **meta) -> Path:
    """Store the Ahn measurement history collected from neutral calibration sentences."""
    SPEAKER_DIR.mkdir(parents=True, exist_ok=True)
    profile = {"speaker": name, "created_utc": datetime.now(timezone.utc).isoformat(),
               "quantiles": {"extension": SPEAKER_EXTENSION_Q, "emphasis": SPEAKER_EMPHASIS_Q,
                             "pause": SPEAKER_PAUSE_Q},
               "history": {k: [float(v) for v in styler.styles.history[k]] for k in HISTORY_KEYS}, **meta}
    path = profile_path(name)
    path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def make_styler(args=None) -> AhnStyler:
    speaker = getattr(args, "ahn_speaker", None)
    if not speaker:
        return AhnStyler(LiveConfig(extension_quantile=getattr(args, "ahn_extension_q", EXTENSION_Q),
                                    emphasis_quantile=getattr(args, "ahn_emphasis_q", EMPHASIS_Q),
                                    pause_quantile=getattr(args, "ahn_pause_q", PAUSE_Q)))
    path = profile_path(speaker)
    if not path.exists():
        raise FileNotFoundError(f"no Ahn speaker profile {path}; record it with STT/ahn_calibrate.py --name {speaker}")
    profile = json.loads(path.read_text(encoding="utf-8"))
    q = profile["quantiles"]
    styler = AhnStyler(LiveConfig(extension_quantile=q["extension"], emphasis_quantile=q["emphasis"],
                                  pause_quantile=q["pause"]))
    for key in HISTORY_KEYS:
        styler.styles.history[key].extend(profile["history"].get(key, []))
    if not getattr(args, "ahn_speaker_adapt", False):
        styler.baseline = copy.deepcopy(styler.styles.history)  # restored before every utterance
    return styler


def finish_utterance(words, stats, args=None, log=None):
    """Call after process_utterance and before live_spans: apply the absolute minimum pause and log
    per-word measurements against the thresholds (for tuning)."""
    min_pause = getattr(args, "ahn_min_pause", MIN_PAUSE_S)
    for word in words:
        if word.get("pause") and word.get("gap_before", 0) < min_pause:
            word["pause"] = False
    if log is not None and stats and not stats.get("warmup"):
        t = stats.get("thresholds") or {}
        fmt = lambda v, f: "-" if v is None else format(v, f)  # noqa: E731
        log.info("ahn thresholds: syllable>%s s, pitch>%s Hz & rms>%s, gap>%s s (min %.2f)",
                 fmt(t.get("duration"), ".3f"), fmt(t.get("pitch"), ".0f"), fmt(t.get("rms"), ".3f"),
                 fmt(t.get("gap"), ".3f"), min_pause)
        log.info("ahn words: %s", "  ".join(
            "{}[{}{}{}] syl {} pitch {} rms {} gap {:.2f}".format(
                w["text"], "~" if any(u.get("extension") for u in w["display_units"]) else "",
                "!" if w.get("emphasis") else "", "…" if w.get("pause") else "",
                fmt(w["display_units"][0].get("duration"), ".3f"), fmt(w["display_units"][0].get("pitch"), ".0f"),
                fmt(w["display_units"][0].get("rms"), ".3f"), w.get("gap_before", 0))
            for w in words))


def begin_utterance(styler: AhnStyler, args=None):
    """Call before process_utterance: unless --ahn-utterance-pause, forget the previous utterance's
    last word so the first word's gap is 0 and only pauses inside this utterance can become '…'.
    With a frozen speaker profile, judge every utterance against the neutral baseline only."""
    if not getattr(args, "ahn_utterance_pause", False):
        styler.previous_word_end = None
    baseline = getattr(styler, "baseline", None)
    if baseline is not None:
        styler.styles.history = copy.deepcopy(baseline)
