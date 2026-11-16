"""Session-causal speech style: color, weight, ~ (extension), ! (emphasis), … (pause).

Word dict contract (utterance-local seconds, matching the reference live-v1 words):
  text, start, end, gap_before, units=[{text, unit_type, start, end, alignment:{status}}]
Emotion/SER output never enters this module.
"""
from __future__ import annotations
from collections import deque
import numpy as np
from .config import RATE, LiveConfig, MappingConfig
from .mapping import pitch_to_color, volume_to_font_weight
from .measure import aggregate_pitch, estimate_pitch, extract_rms


def _hangul_count(text):
    return sum("가" <= c <= "힣" for c in text)


def _syllable_aligned(word):
    hangul = [u for u in word.get("units", []) if u.get("unit_type") == "hangul_syllable"]
    if not hangul:
        return False
    if not all(u["alignment"]["status"] == "aligned" and u.get("start") is not None
               and word["start"] <= u["start"] < u["end"] <= word["end"] for u in hangul):
        return False
    return all(a["end"] <= b["start"] for a, b in zip(hangul, hangul[1:]))


class OnlineStyles:
    def __init__(self, config: LiveConfig | None = None, mapping: MappingConfig | None = None):
        self.config = config or LiveConfig.load()
        self.mapping = mapping
        self.history = {k: deque(maxlen=self.config.history_units)
                        for k in ("pitch", "rms", "duration", "gap")}

    def map(self, words, samples, track):
        """Measure `words` against `samples`, update history, then style the same words.

        Current utterance enters the history first; future audio is never used.
        Words are mutated: granularity, display_units, pause, emphasis.
        """
        measurements = []
        fallback = 0
        for word in words:
            good = _syllable_aligned(word)
            units = word["units"] if good else [dict(text=word["text"], start=word["start"],
                                                     end=word["end"])]
            word["granularity"] = "syllable" if good else "word_fallback"
            fallback += not good
            word["display_units"] = []
            for unit in units:
                start, end = unit.get("start"), unit.get("end")
                timed = start is not None and end is not None and end > start
                if timed:
                    rms = extract_rms(samples[round(start * RATE):round(end * RATE)])
                    pitch = aggregate_pitch(track, start, end)
                    # Fallback: word span / Hangul count; never split time per syllable.
                    duration = (end - start) if good else (end - start) / max(1, _hangul_count(unit["text"]))
                else:
                    rms = pitch = duration = None
                item = dict(text=unit["text"], start=start, end=end, rms=rms, pitch=pitch,
                            duration=duration,
                            measurement="syllable" if good and timed else "word_proxy" if timed else "non_acoustic")
                word["display_units"].append(item)
                if timed:
                    measurements.append(item)
            if word["gap_before"] > 0:
                self.history["gap"].append(float(word["gap_before"]))
        for item in measurements:
            for key in ("pitch", "rms", "duration"):
                value = item[key]
                if value is not None and np.isfinite(value):
                    self.history[key].append(float(value))

        def quantile(key, q):
            return float(np.quantile(self.history[key], q)) if self.history[key] else None

        low, median, high = (quantile("pitch", q) for q in (0, .5, 1))
        vlow, vhigh = (quantile("rms", q) for q in (0, 1))
        cfg = self.config
        thresholds = dict(duration=quantile("duration", cfg.extension_quantile),
                          pitch=quantile("pitch", cfg.emphasis_quantile),
                          rms=quantile("rms", cfg.emphasis_quantile),
                          gap=quantile("gap", cfg.pause_quantile))
        warm = len(self.history["duration"]) >= cfg.warmup_units
        for word in words:
            emphasis = False
            word["pause"] = bool(warm and thresholds["gap"] is not None
                                 and word["gap_before"] > thresholds["gap"])
            for unit in word["display_units"]:
                pitch, rms, duration = unit["pitch"], unit["rms"], unit["duration"]
                unit["color"] = pitch_to_color(pitch, low, median, high, config=self.mapping)
                unit["font_weight"] = volume_to_font_weight(rms, vlow, vhigh, config=self.mapping)
                unit["extension"] = bool(warm and duration is not None and thresholds["duration"] is not None
                                         and duration > thresholds["duration"]
                                         and rms is not None and rms > cfg.silence_rms)
                # Same unit must satisfy both pitch and RMS; no cross-syllable mixing.
                emphasis |= bool(warm and pitch is not None and thresholds["pitch"] is not None
                                 and pitch > thresholds["pitch"]
                                 and rms is not None and thresholds["rms"] is not None
                                 and rms > thresholds["rms"])
            word["emphasis"] = emphasis
        return dict(warmup=not warm, counts={k: len(v) for k, v in self.history.items()},
                    thresholds=thresholds, fallback_words=fallback, total_words=len(words))


class AhnStyler:
    """Per-session wrapper: pitch track, session-clock gaps, then OnlineStyles."""

    def __init__(self, config: LiveConfig | None = None, mapping: MappingConfig | None = None):
        self.config = config or LiveConfig.load()
        self.styles = OnlineStyles(self.config, mapping)
        self.previous_word_end = None  # session clock, carried across utterances

    def process_utterance(self, words, samples, origin=0.0, track=None):
        """`words` and `samples` are utterance-local; `origin` is the utterance start on the session clock.

        Returns statistics; `words` gain gap_before/styles but keep local times.
        """
        samples = np.asarray(samples, dtype=np.float32)
        previous = self.previous_word_end
        for word in words:
            start = origin + word["start"]
            word["gap_before"] = max(0.0, start - previous) if previous is not None else 0.0
            previous = origin + word["end"]
        track = track or estimate_pitch(samples, self.config.silence_rms)
        stats = self.styles.map(words, samples, track)
        self.previous_word_end = previous
        return stats
