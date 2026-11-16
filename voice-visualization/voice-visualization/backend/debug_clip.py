"""Deterministic development excerpts derived from authoritative full analysis."""
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from urllib.parse import quote, unquote

import numpy as np

from backend.schemas import Audio, Segment, Timeline
from backend.speech_style import eligible_word

COMPONENTS = (
    "speech_coverage", "word_count", "valid_f0_ratio", "rms_variation", "f0_variation",
    "duration_variation", "gap_variation", "representativeness",
)


@dataclass(frozen=True)
class DebugClipConfig:
    duration: float
    min_duration: float
    max_duration: float
    candidate_step_seconds: float
    avoid_intro_seconds: float
    avoid_outro_seconds: float
    boundary_adjustment_seconds: float
    weights: dict[str, float]

    def __post_init__(self):
        values = [getattr(self, name) for name in ("duration", "min_duration", "max_duration", "candidate_step_seconds",
                                                    "avoid_intro_seconds", "avoid_outro_seconds", "boundary_adjustment_seconds")]
        if not all(math.isfinite(value) and value >= 0 for value in values):
            raise ValueError("Debug configuration values must be finite and nonnegative")
        if not 0 < self.min_duration <= self.duration <= self.max_duration or self.candidate_step_seconds <= 0:
            raise ValueError("Debug duration must lie within the configured development range")
        if set(self.weights) != set(COMPONENTS) or any(not math.isfinite(w) or w < 0 for w in self.weights.values()) or sum(self.weights.values()) <= 0:
            raise ValueError("Debug scoring requires all eight nonnegative component weights")

    @classmethod
    def load(cls, path):
        import yaml
        with Path(path).open(encoding="utf-8") as source:
            data = yaml.safe_load(source)
        try:
            return cls(**data)
        except TypeError as error:
            raise ValueError(f"Malformed debug clip config: {error}") from error


def iqr(values):
    valid = [float(v) for v in values if v is not None and math.isfinite(v)]
    return float(np.quantile(valid, .75) - np.quantile(valid, .25)) if valid else 0.0


def nearest_boundary(target, boundaries, adjustment):
    closest = min(boundaries, key=lambda time: (abs(time - target), time))
    return closest if abs(closest - target) <= adjustment else None


def choose_debug_window(timeline, config):
    all_words = [word for segment in timeline.segments for word in segment.words]
    eligible = [word for word in all_words if eligible_word(word)]
    if not eligible:
        raise ValueError("No analyzed canonical words available for automatic debug selection")
    duration = timeline.audio.duration
    # Word starts/ends are safe because the canonical schema forbids overlapping words.
    boundaries = sorted({0.0, duration, *[w.start for w in all_words], *[w.end for w in all_words]})
    full_rms = [w.acoustic.rms for w in eligible]
    full_f0 = [w.acoustic.f0_hz for w in eligible if w.acoustic.f0_hz is not None]
    candidates = []
    avoidance_used = duration >= config.duration + config.avoid_intro_seconds + config.avoid_outro_seconds
    for avoid_edges in ([True, False] if avoidance_used else [False]):
        lower = config.avoid_intro_seconds if avoid_edges else 0.0
        upper = duration - (config.avoid_outro_seconds if avoid_edges else 0.0)
        target_duration = min(config.duration, duration)
        starts = list(np.arange(lower, max(lower, upper - target_duration) + 1e-9, config.candidate_step_seconds))
        starts.append(max(lower, upper - target_duration))
        seen = set()
        for target in starts:
            start = nearest_boundary(float(target), boundaries, config.boundary_adjustment_seconds)
            if start is None:
                continue
            end = nearest_boundary(min(start + target_duration, duration), boundaries, config.boundary_adjustment_seconds)
            if end is None or end <= start or start < lower or end > upper or (start, end) in seen:
                continue
            # Never silently include a partly cut canonical word, including fallback entries.
            if any(w.start < start < w.end or w.start < end < w.end for w in all_words):
                continue
            seen.add((start, end))
            words = [w for w in eligible if w.start >= start and w.end <= end]
            if not words:
                continue
            rms_values = [w.acoustic.rms for w in words]
            f0_values = [w.acoustic.f0_hz for w in words if w.acoustic.f0_hz is not None]
            deviations = []
            for local, full in [(rms_values, full_rms), (f0_values, full_f0)]:
                if local and full:
                    scale = iqr(full)
                    difference = abs(float(np.median(local) - np.median(full)))
                    deviations.append(difference / scale if scale else (0.0 if difference == 0 else math.inf))
            raw = {
                "speech_coverage": sum(w.end - w.start for w in words) / (end - start),
                "word_count": len(words), "valid_f0_ratio": len(f0_values) / len(words),
                "rms_variation": iqr(rms_values), "f0_variation": iqr(f0_values),
                "duration_variation": iqr(w.end - w.start for w in words),
                "gap_variation": iqr(w.pause_before for w in words),
                "representativeness": 1 / (1 + float(np.mean(deviations))) if deviations else 0.0,
            }
            candidates.append({"source_start": start, "source_end": end, "duration": end - start, "raw_components": raw})
        if candidates:
            avoidance_used = avoid_edges
            break
    if not candidates:
        raise ValueError("No safe candidate window found; review full timing or increase boundary adjustment in config")
    for candidate in candidates:
        normalized = {}
        for component in COMPONENTS:
            value = candidate["raw_components"][component]
            if component in ("speech_coverage", "valid_f0_ratio", "representativeness"):
                normalized[component] = value
            else:
                values = [c["raw_components"][component] for c in candidates]
                low, high = min(values), max(values)
                normalized[component] = (value - low) / (high - low) if high > low else 0.0
        candidate["normalized_components"] = normalized
        candidate["selection_score"] = sum(normalized[name] * config.weights[name] for name in COMPONENTS) / sum(config.weights.values())
    chosen = max(candidates, key=lambda c: (c["selection_score"], -c["source_start"]))
    return {**chosen, "candidate_count": len(candidates), "intro_outro_avoidance_used": avoidance_used,
            "selection_method": "speech_density_acoustic_variation_v1", "configuration": asdict(config)}


def derive_debug_timeline(full, source_start, source_end, audio_src):
    if source_start < 0 or source_end > full.audio.duration + 1e-9 or source_end <= source_start:
        raise ValueError("Debug range must lie inside the authoritative full timeline")
    if "speech_style_analysis" not in full.metadata or full.metadata.get("debug_clip"):
        raise ValueError("Debug timeline requires authoritative full speech-style analysis")
    segments = []
    omitted = []
    for source_segment in full.segments:
        selected = []
        for source_word in source_segment.words:
            complete = source_word.start >= source_start - 1e-9 and source_word.end <= source_end + 1e-9
            intersects = source_word.end > source_start and source_word.start < source_end
            if intersects and not complete:
                omitted.append(source_word.id)
            if not complete or not intersects:
                continue
            word = deepcopy(source_word)
            word.start = max(0.0, word.start - source_start)
            word.end = min(source_end - source_start, word.end - source_start)
            for unit in word.units:
                if unit.start is not None:
                    unit.start -= source_start
                    unit.end -= source_start
            if not selected:
                word.separator = ""
            selected.append(word)
        if selected:
            text = "".join((w.separator if w.separator is not None else (" " if i else "")) + w.text for i, w in enumerate(selected))
            segments.append(Segment(source_segment.id, max(0, source_segment.start - source_start),
                                    min(source_end, source_segment.end) - source_start, text, selected))
    if not segments:
        raise ValueError("Debug range contains no complete caption words")
    metadata = deepcopy(full.metadata)
    if 'syllable_alignment' in metadata:
        metadata['syllable_alignment'].update(scope='inherited_full_recording', source_offset=source_start)
    metadata["visual_mapping_enabled"] = bool(full.metadata.get("visual_mapping") and full.metadata.get("visual_mapping_enabled"))
    metadata["debug_clip"] = {"source_start": source_start, "source_end": source_end,
                               "partial_words_omitted": omitted, "normalization_scope": "full_recording",
                               "threshold_scope": "full_recording", "experimental_stimulus": False,
                               "first_word_gap_context": "retained from full speech, including context before the clip"}
    return Timeline(full.version, Audio(audio_src, source_end - source_start), deepcopy(full.normalization), segments, metadata)


def write_audio_excerpt(source, output, start, end):
    """Decode source without DSP and save native-rate/channel FLOAT WAV samples."""
    import av
    import soundfile as sf
    chunks = []
    cursor = 0
    with av.open(str(source)) as container:
        stream = container.streams.audio[0]
        rate = stream.codec_context.sample_rate
        channels = len(stream.codec_context.layout.channels)
        source_format, codec = container.format.name, stream.codec_context.name
        first, last = round(start * rate), round(end * rate)
        resampler = av.AudioResampler(format="fltp", layout=stream.codec_context.layout, rate=rate)
        for decoded in container.decode(stream):
            for frame in resampler.resample(decoded):
                samples = frame.to_ndarray()
                left, right = max(0, first - cursor), min(samples.shape[1], last - cursor)
                if right > left:
                    chunks.append(samples[:, left:right].T.copy())
                cursor += samples.shape[1]
            if cursor >= last:
                break
        if cursor < last:
            for frame in resampler.resample(None):
                samples = frame.to_ndarray()
                left, right = max(0, first - cursor), min(samples.shape[1], last - cursor)
                if right > left:
                    chunks.append(samples[:, left:right].T.copy())
                cursor += samples.shape[1]
    samples = np.concatenate(chunks, axis=0) if chunks else np.empty((0, channels), dtype=np.float32)
    if len(samples) != last - first or not len(samples):
        raise ValueError("Selected excerpt exceeds usable decoded source samples")
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), samples, rate, format="WAV", subtype="FLOAT")
    return {"source_start": first / rate, "source_end": last / rate, "duration": len(samples) / rate,
            "sample_rate": rate, "channels": channels, "sample_count": len(samples),
            "source_container": source_format, "source_codec": codec, "output_encoding": "WAV IEEE FLOAT32",
            "audio_processing": "decode/float representation only; native rate/channels; no DSP"}


def make_debug_clip(timeline_path, audio_path, output_audio, output_timeline, config, metadata_path=None):
    timeline_path, audio_path = Path(timeline_path).resolve(), Path(audio_path).resolve()
    output_audio, output_timeline = Path(output_audio).resolve(), Path(output_timeline).resolve()
    metadata_path = (Path(metadata_path) if metadata_path else output_timeline.with_name(output_timeline.stem.removesuffix("_timeline") + "_metadata.json")).resolve()
    outputs = {output_audio, output_timeline, metadata_path}
    if len(outputs) != 3 or outputs.intersection({audio_path, timeline_path}):
        raise ValueError("Debug outputs must be distinct and must not overwrite authoritative source artifacts")
    full = Timeline.load(timeline_path)
    expected_audio = (timeline_path.parent / unquote(full.audio.src)).resolve()
    if expected_audio != audio_path or full.metadata.get("source_audio") != audio_path.name:
        raise ValueError("Audio path must match the full timeline's authoritative source")
    if "speech_style_analysis" not in full.metadata or full.metadata.get("debug_clip"):
        raise ValueError("Select from a full analyzed timeline; do not calibrate a debug subset")
    selection = choose_debug_window(full, config)
    audio_metadata = write_audio_excerpt(audio_path, output_audio, selection["source_start"], selection["source_end"])
    audio_src = quote(os.path.relpath(output_audio, output_timeline.parent).replace(os.sep, "/"), safe="/")
    debug = derive_debug_timeline(full, audio_metadata["source_start"], audio_metadata["source_end"], audio_src)
    debug.metadata["debug_clip"]["source_timeline"] = timeline_path.name
    debug.metadata["debug_clip"]["source_timeline_sha256"] = hashlib.sha256(timeline_path.read_bytes()).hexdigest()
    output_timeline.parent.mkdir(parents=True, exist_ok=True)
    data = asdict(debug)
    Timeline.from_dict(data)
    output_timeline.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if "visual_mapping" in debug.metadata:
        from backend.ahn_mapping import save_visualization_report
        save_visualization_report(debug, output_timeline)
    metadata = {**selection, **audio_metadata, "source": audio_path.name, "output": output_audio.name,
                "source_timeline": timeline_path.name, "output_timeline": output_timeline.name,
                "generated_at": datetime.now(timezone.utc).isoformat(), "experimental_stimulus": False,
                "partial_words_omitted": debug.metadata["debug_clip"]["partial_words_omitted"],
                "selection_criteria": "speech coverage, word count, F0 coverage, IQR variation, representative RMS/F0 medians",
                "threshold_scope": "full_recording", "resolved_thresholds": full.metadata["speech_style_analysis"]["thresholds"]}
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return metadata
