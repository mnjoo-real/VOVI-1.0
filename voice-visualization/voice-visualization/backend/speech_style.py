"""Provisional semantic detection from measured values. No audio, ASR, or mapping."""
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import unicodedata

import numpy as np

from backend.schemas import DerivedFeatures, Style

logger = logging.getLogger(__name__)
THRESHOLD_NAMES = (
    "extension_duration_per_syllable", "extension_min_rms",
    "emphasis_pitch_hz", "emphasis_rms", "pause_gap_seconds",
)


def valid_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


@dataclass(frozen=True)
class ThresholdStrategy:
    strategy: str
    quantile: float | None = None
    value: float | None = None

    def __post_init__(self):
        if self.strategy == "quantile":
            if not valid_number(self.quantile) or self.quantile > 1 or self.value is not None:
                raise ValueError("Quantile strategy requires quantile in [0, 1] and no fixed value")
        elif self.strategy == "fixed":
            if not valid_number(self.value) or self.quantile is not None:
                raise ValueError("Fixed strategy requires a finite nonnegative value and no quantile")
        else:
            raise ValueError("Threshold strategy must be quantile or fixed")


@dataclass(frozen=True)
class SpeechStyleConfig:
    authoritative_source: str
    granularity: str
    thresholds: dict[str, ThresholdStrategy]
    diagnostic_quantiles: list[float]
    pause_reference_seconds: float | None = None

    def __post_init__(self):
        if self.pause_reference_seconds is not None and not valid_number(self.pause_reference_seconds):
            raise ValueError("Pause reference must be finite and nonnegative")
        if self.granularity != "word_proxy" or not self.authoritative_source or Path(self.authoritative_source).name != self.authoritative_source:
            raise ValueError("Configuration requires word_proxy granularity and an authoritative source filename")
        if set(self.thresholds) != set(THRESHOLD_NAMES) or not all(isinstance(s, ThresholdStrategy) for s in self.thresholds.values()):
            raise ValueError("Configuration must specify all five threshold strategies")
        if not self.diagnostic_quantiles or any(not valid_number(q) or q > 1 for q in self.diagnostic_quantiles):
            raise ValueError("Diagnostic quantiles must be in [0, 1]")

    @classmethod
    def load(cls, path):
        import yaml
        with Path(path).open(encoding="utf-8") as source:
            data = yaml.safe_load(source)
        try:
            return cls(**{**data, "thresholds": {name: ThresholdStrategy(**value) for name, value in data["thresholds"].items()}})
        except (KeyError, TypeError, AttributeError) as error:
            raise ValueError(f"Malformed speech-style config: {error}") from error


def korean_syllable_count(text):
    return sum("가" <= char <= "힣" for char in unicodedata.normalize("NFC", text))


def derive_duration_proxy(text, duration):
    normalized = unicodedata.normalize("NFC", text)
    count = korean_syllable_count(normalized)
    # Unknown English/number pronunciation must not inflate a Hangul-only proxy.
    mixed_pronunciation = any(char.isalnum() and not "가" <= char <= "힣" for char in normalized)
    available = count > 0 and not mixed_pronunciation and valid_number(duration) and duration > 0
    return DerivedFeatures(count, duration / count if available else None, available)


def resolve_threshold(values, strategy):
    valid = [float(value) for value in values if valid_number(value)]
    if not valid:
        return None
    if strategy.strategy == "fixed":
        return float(strategy.value)
    return float(np.quantile(valid, strategy.quantile, method="linear"))


def exceeds(value, threshold):
    return valid_number(value) and valid_number(threshold) and value > threshold


def detect_extension(duration_per_syllable, rms, duration_threshold, min_rms_threshold):
    return exceeds(duration_per_syllable, duration_threshold) and exceeds(rms, min_rms_threshold)


def detect_emphasis(f0_hz, rms, pitch_threshold, rms_threshold):
    return exceeds(f0_hz, pitch_threshold) and exceeds(rms, rms_threshold)


def detect_pause(gap_before, gap_threshold):
    return exceeds(gap_before, gap_threshold)


def eligible_word(word):
    return (word.timing_source == "word" and word.end > word.start and word.acoustic is not None
            and valid_number(word.acoustic.rms) and word.acoustic.status not in ("invalid_interval", "segment_fallback"))


def detect_word_styles(word, thresholds):
    if not eligible_word(word):
        return Style()
    proxy = word.derived or derive_duration_proxy(word.text, word.end - word.start)
    pitch = word.acoustic.f0_hz if word.acoustic.voiced_frame_count > 0 else None
    return Style(
        emphasis=detect_emphasis(pitch, word.acoustic.rms, thresholds["emphasis_pitch_hz"], thresholds["emphasis_rms"]),
        extension=detect_extension(proxy.duration_per_syllable, word.acoustic.rms,
                                   thresholds["extension_duration_per_syllable"], thresholds["extension_min_rms"]),
        pause_before=detect_pause(word.pause_before, thresholds["pause_gap_seconds"]),
    )


def event_list(timeline):
    events = []
    for segment in timeline.segments:
        for word in segment.words:
            labels = [name for name, enabled in asdict(word.style).items() if enabled]
            if labels:
                events.append({"id": word.id, "word": word.text, "start": word.start, "end": word.end,
                               "styles": labels, "duration": word.duration, "gap_before": word.pause_before,
                               "derived": asdict(word.derived) if word.derived else None,
                               "acoustic": asdict(word.acoustic) if word.acoustic else None})
    return events


def apply_speech_styles(timeline, config):
    if timeline.metadata.get("source_audio") != config.authoritative_source or timeline.metadata.get("debug_clip"):
        raise ValueError("Resolve primary thresholds on the authoritative full recording only")
    words = [word for segment in timeline.segments for word in segment.words]
    eligible = [word for word in words if eligible_word(word)]
    for word in words:
        word.derived = derive_duration_proxy(word.text, word.end - word.start) if eligible_word(word) else DerivedFeatures(korean_syllable_count(word.text))
    fmin = timeline.metadata.get("audio_features", {}).get("fmin_hz", 0)
    fmax = timeline.metadata.get("audio_features", {}).get("fmax_hz", math.inf)
    distributions = {
        "extension_duration_per_syllable": [w.derived.duration_per_syllable for w in eligible if w.derived.extension_available],
        "extension_min_rms": [w.acoustic.rms for w in eligible],
        "emphasis_pitch_hz": [w.acoustic.f0_hz for w in eligible if w.acoustic.voiced_frame_count > 0 and w.acoustic.f0_hz is not None and fmin <= w.acoustic.f0_hz <= fmax],
        "emphasis_rms": [w.acoustic.rms for w in eligible],
        "pause_gap_seconds": [w.pause_before for w in eligible if valid_number(w.pause_before) and w.pause_before > 0],
    }
    preserve_pause = config.pause_reference_seconds is not None and timeline.metadata.get("timing", {}).get("gap_semantics") == "global_chronological_adjacency"
    thresholds = {name: config.pause_reference_seconds if name == "pause_gap_seconds" and preserve_pause
                  else resolve_threshold(distributions[name], config.thresholds[name]) for name in THRESHOLD_NAMES}
    diagnostic = {}
    for name, values in distributions.items():
        diagnostic[name] = {"valid_count": len(values), "quantiles": {
            str(q): float(np.quantile(values, q, method="linear")) if values else None for q in config.diagnostic_quantiles}}
        if thresholds[name] is None:
            warning = f"[Style] Empty {name} distribution; related detection unavailable"
            timeline.metadata.setdefault("warnings", []).append(warning)
            logger.warning(warning)
    for word in words:
        word.style = detect_word_styles(word, thresholds)
    counts = {}
    for label in ("extension", "emphasis", "pause_before"):
        count = sum(getattr(word.style, label) for word in eligible)
        percentage = count / len(eligible) * 100 if eligible else 0.0
        counts[label] = {"count": count, "percentage": percentage}
        logger.info("[Style] %s: %d / %d (%.2f%%)", label, count, len(eligible), percentage)
    analysis = {
        "granularity": config.granularity, "scope": "full_recording", "source_audio": config.authoritative_source,
        "full_audio_duration": timeline.audio.duration, "analyzed_at": datetime.now(timezone.utc).isoformat(),
        "thresholds": thresholds, "strategies": {name: asdict(strategy) for name, strategy in config.thresholds.items()},
        "quantile_method": "linear", "defaults_status": "PROVISIONAL DEVELOPMENT DEFAULTS; not paper-reported constants",
        "total_timeline_words": len(words), "total_analyzed_words": len(eligible), "counts": counts,
        "distributions": diagnostic, "gap_population": "strictly positive eligible global gaps" if timeline.metadata.get("timing") else "strictly positive valid within-segment gaps",
        "pause_threshold_reference": config.pause_reference_seconds if preserve_pause else None,
        "extension_proxy": "duration / NFC Hangul syllable blocks; mixed alphanumeric pronunciation is unavailable",
    }
    timeline.metadata["speech_style_analysis"] = analysis
    timeline.metadata["visual_mapping_enabled"] = False
    return analysis


def save_style_artifacts(timeline, output_timeline):
    output = Path(output_timeline)
    stem = output.stem.removesuffix("_timeline")
    for suffix, data in [("_detection_report", timeline.metadata["speech_style_analysis"]),
                         ("_detected_events", event_list(timeline))]:
        path = output.with_name(stem + suffix + ".json")
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
