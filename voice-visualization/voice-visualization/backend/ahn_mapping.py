"""Pure visualization mappings; no speech detection or acoustic analysis."""
import math
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
from pathlib import Path
import re

from backend.schemas import MappedVisual


@dataclass(frozen=True)
class MappingConfig:
    low_color: str
    neutral_color: str
    high_color: str
    font_weights: tuple
    punctuation: dict
    suffix_order: tuple

    def __post_init__(self):
        if any(not isinstance(c, str) or not re.fullmatch(r"#[0-9A-Fa-f]{6}", c) for c in (self.low_color, self.neutral_color, self.high_color)):
            raise ValueError("Mapping colors must be six-digit hex colors")
        if self.font_weights != (300, 500, 700, 900):
            raise ValueError("Mapping requires weights 300, 500, 700, 900")
        if set(self.punctuation) != {"extension", "emphasis", "pause_before"} or any(not isinstance(v, str) or not v for v in self.punctuation.values()):
            raise ValueError("Mapping requires three nonempty presentation markers")
        if len(self.suffix_order) != 2 or set(self.suffix_order) != {"extension", "emphasis"}:
            raise ValueError("Suffix order must contain extension and emphasis once each")

    @classmethod
    def load(cls, path):
        import yaml
        with Path(path).open(encoding="utf-8") as source:
            data = yaml.safe_load(source)
        try:
            pitch, volume, punctuation = data["pitch_mapping"], data["volume_mapping"], data["punctuation"]
            return cls(pitch["low_color"], pitch["neutral_color"], pitch["high_color"],
                       tuple(volume["font_weights"]), {k: punctuation[k] for k in ("extension", "emphasis", "pause_before")},
                       tuple(punctuation["suffix_order"]))
        except (KeyError, TypeError) as error:
            raise ValueError(f"Malformed Ahn mapping configuration: {error}") from error


@lru_cache(maxsize=1)
def default_config():
    return MappingConfig.load(Path(__file__).resolve().parents[1] / "config/ahn.yaml")


def _finite(*values):
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Mapping inputs must be finite")


def pitch_to_color(pitch, min_pitch, median_pitch, max_pitch, *, config=None):
    config = config or default_config()
    if any(v is None for v in (pitch, min_pitch, median_pitch, max_pitch)):
        return config.neutral_color
    _finite(pitch, min_pitch, median_pitch, max_pitch)
    if not min_pitch <= median_pitch <= max_pitch:
        raise ValueError("Pitch range must be ordered")
    # Neutral wins when endpoints coincide with the median.
    if pitch == median_pitch or min_pitch == max_pitch:
        return config.neutral_color
    pitch = max(min_pitch, min(max_pitch, pitch))
    if pitch == median_pitch:
        return config.neutral_color
    if pitch < median_pitch:
        start, end = config.low_color, config.neutral_color
        fraction = (pitch - min_pitch) / (median_pitch - min_pitch)
    else:
        start, end = config.neutral_color, config.high_color
        fraction = (pitch - median_pitch) / (max_pitch - median_pitch)
    channels = [round(int(start[i:i+2], 16) * (1-fraction) + int(end[i:i+2], 16) * fraction) for i in (1, 3, 5)]
    return "#" + "".join(f"{channel:02X}" for channel in channels)


def volume_to_font_weight(volume, min_volume, max_volume, *, config=None):
    config = config or default_config()
    if any(v is None for v in (volume, min_volume, max_volume)):
        return 500
    _finite(volume, min_volume, max_volume)
    if min_volume > max_volume:
        raise ValueError("Volume range must be ordered")
    if min_volume == max_volume:
        return 500
    fraction = max(0, min(1, (volume-min_volume)/(max_volume-min_volume)))
    return config.font_weights[min(3, int(fraction * 4))]


def style_to_markers(style, *, config=None):
    config = config or default_config()
    return {name + "_marker": config.punctuation[name] if getattr(style, name) else None
            for name in ("extension", "emphasis", "pause_before")}


def map_visual(acoustic, style, normalization, *, config=None):
    """Pure mapping of already measured values and already detected labels."""
    config = config or default_config()
    pitch, volume = normalization.pitch, normalization.volume
    usable = acoustic is not None and acoustic.status not in ("invalid_interval", "segment_fallback")
    f0 = acoustic.f0_hz if usable and acoustic.voiced_frame_count > 0 else None
    rms = acoustic.rms if usable else None
    color = pitch_to_color(f0, pitch.min if pitch else None, pitch.median if pitch else None,
                           pitch.max if pitch else None, config=config)
    weight = volume_to_font_weight(rms, volume.min if volume else None, volume.max if volume else None, config=config)
    return MappedVisual(color, weight, **style_to_markers(style, config=config))


def mapping_metadata(full, config):
    analysis = full.metadata.get("speech_style_analysis", {})
    if full.metadata.get("debug_clip") or analysis.get("scope") != "full_recording" or analysis.get("source_audio") != full.metadata.get("source_audio"):
        raise ValueError("Mapping context must originate from an authoritative full analyzed recording")
    pitch, volume = full.normalization.pitch, full.normalization.volume
    if pitch is None or volume is None:
        raise ValueError("Mapping requires full recording normalization statistics")
    return {
        "granularity": "word", "scope": "full_recording", "source_audio": full.metadata["source_audio"],
        "full_audio_duration": full.audio.duration,
        "pitch": {"min_hz": pitch.min, "median_hz": pitch.median, "max_hz": pitch.max,
                  "valid_count": pitch.valid_count, "low_color": config.low_color,
                  "neutral_color": config.neutral_color, "high_color": config.high_color,
                  "strategy": "piecewise_linear_rgb", "missing": "neutral", "rounding": "nearest_integer_ties_to_even"},
        "volume": {"min_rms": volume.min, "max_rms": volume.max, "valid_count": volume.valid_count,
                   "font_weights": list(config.font_weights), "strategy": "equal_range_bins",
                   "bin_edges": [volume.min + (volume.max-volume.min)*i/4 for i in range(1, 4)] if volume.min is not None else [],
                   "boundary_rule": "internal boundary belongs to upper bin; clamp outside range", "missing_or_collapsed": 500},
        "punctuation": {**config.punctuation, "suffix_order": list(config.suffix_order),
                        "ordering_status": "implementation convention; not paper-derived", "canonical_text_modified": False},
    }


def apply_visual_mapping(timeline, *, full_context=None, config=None):
    """Enrich only visuals. Debug input requires an explicitly supplied full context."""
    from copy import deepcopy
    config = config or default_config()
    full = full_context or timeline
    metadata = mapping_metadata(full, config)
    if timeline.normalization != full.normalization or timeline.metadata.get("speech_style_analysis") != full.metadata.get("speech_style_analysis"):
        raise ValueError("Timeline must retain full-source normalization and detection context")
    if timeline.metadata.get("source_audio") != full.metadata.get("source_audio"):
        raise ValueError("Timeline source must match its mapping context")
    for segment in timeline.segments:
        for word in segment.words:
            word.visual = map_visual(word.acoustic, word.style, full.normalization, config=config)
            for unit in word.units:
                if hasattr(unit, 'unit_type'):
                    continue  # Milestone 6 units have no acoustic or visual channel.
                unit.visual = map_visual(unit.acoustic, unit.style, full.normalization, config=config) if unit.acoustic else None
    timeline.metadata["visual_mapping"] = deepcopy(metadata)
    timeline.metadata["visual_mapping_enabled"] = True
    return visualization_report(timeline)


def visualization_report(timeline):
    words = [w for s in timeline.segments for w in s.words]
    counts = Counter(w.visual.font_weight for w in words)
    cues = {label: sum(getattr(w.visual, label + "_marker") is not None for w in words)
            for label in ("extension", "emphasis", "pause_before")}
    return {"source_audio": timeline.metadata["source_audio"], "development_subset": bool(timeline.metadata.get("debug_clip")),
            "total_words": len(words), "words_with_valid_pitch": sum(w.acoustic is not None and w.acoustic.f0_hz is not None and w.acoustic.voiced_frame_count > 0 for w in words),
            "visual_mapping": timeline.metadata["visual_mapping"],
            "font_weight_counts": {str(weight): counts[weight] for weight in (300, 500, 700, 900)},
            "cue_counts": cues, "words_with_multiple_cues": sum(sum(getattr(w.visual, k + "_marker") is not None for k in cues) > 1 for w in words),
            "interpretation": "development diagnostics; not research outcomes"}


def save_visualization_report(timeline, output_timeline):
    output = Path(output_timeline)
    report = output.with_name(output.stem.removesuffix("_timeline") + "_visualization_report.json")
    report.write_text(json.dumps(visualization_report(timeline), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
