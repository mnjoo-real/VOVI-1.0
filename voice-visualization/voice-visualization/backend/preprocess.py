"""One ASR pass followed by raw measurement, validation, and serialization."""
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
import hashlib
import logging
import os
from pathlib import Path
from urllib.parse import quote

from backend.asr import STTConfig, transcribe_audio
from backend.schemas import Audio, Normalization, Segment, Timeline, Word, timing

logger = logging.getLogger(__name__)


def segment_words(segment, segment_id, tolerance):
    """Preserve text exactly, including punctuation and inter-token separators."""
    words = []
    cursor = 0
    previous_end = segment.start
    for index, source in enumerate(segment.words, 1):
        text = source.text.strip()
        if not text:
            continue
        if source.start is None or source.end is None:
            raise ValueError("missing word timing")
        timing(source.start, source.end)
        start, end = source.start, source.end
        if start < previous_end:
            if previous_end - start > tolerance:
                raise ValueError("overlapping word timestamps")
            start = previous_end
        if end > segment.end:
            if end - segment.end > tolerance:
                raise ValueError("word exceeds segment bounds")
            end = segment.end
        if end < start:
            if start - end > tolerance:
                raise ValueError("word ends before its corrected start")
            end = start
        position = segment.text.find(text, cursor)
        if position < 0 or segment.text[cursor:position].strip():
            raise ValueError("word text does not reconstruct ASR segment text")
        separator = segment.text[cursor:position]
        gap = max(0.0, source.start - previous_end) if words else 0.0
        words.append(Word(f"word_{segment_id:04d}_{index:04d}", text, start, end,
                          pause_before=gap, separator=separator))
        previous_end = end
        cursor = position + len(text)
    if not words or cursor != len(segment.text):
        raise ValueError("incomplete word text or missing word timestamps")
    return words


def build_timeline(result, audio_src, config, source_filename):
    warnings = list(result.warnings)
    segments = []
    previous_end = 0.0
    for index, source in enumerate(result.segments, 1):
        timing(source.start, source.end)
        if source.start < previous_end or source.end > result.duration:
            raise ValueError(f"Segment {index}: timestamps overlap or exceed decoded audio duration")
        previous_end = source.end
        if not source.text.strip():
            continue
        try:
            words = segment_words(source, index, config.timing_tolerance_seconds)
        except ValueError as error:
            message = f"Segment {index}: {error}; using segment_fallback (no word paint-on timing)"
            warnings.append(message)
            logger.warning("[Timeline] %s", message)
            words = [Word(f"word_{index:04d}_0001", source.text, source.start, source.end,
                          separator="", timing_source="segment_fallback")]
        segments.append(Segment(f"seg_{index:04d}", source.start, source.end, source.text, words))
    try:
        engine_version = version("faster-whisper")
    except PackageNotFoundError:
        engine_version = None
    # Local model paths are reduced to a name; artifacts must not expose machine paths.
    model_path = Path(config.model)
    model_name = model_path.name if model_path.is_absolute() or model_path.exists() else config.model
    metadata = {
        "source_audio": source_filename,
        "stt_engine": "faster-whisper",
        "stt_engine_version": engine_version,
        "stt_model": model_name,
        "language": result.language,
        "language_probability": result.language_probability,
        "device": config.device,
        "compute_type": config.compute_type,
        "beam_size": config.beam_size,
        "word_timestamps": True,
        "asr_segment_count": len(result.segments),
        "asr_word_count": sum(len(segment.words) for segment in result.segments),
        "timing_tolerance_seconds": config.timing_tolerance_seconds,
        "preprocessed_at": datetime.now(timezone.utc).isoformat(),
        "schema_version": "0.1",
        "duration_source": "faster-whisper decoded media duration",
        "warnings": warnings,
    }
    timeline = Timeline("0.1", Audio(audio_src, result.duration), Normalization(None, None), segments, metadata)
    from backend.timing import apply_global_gaps
    apply_global_gaps(timeline)
    return timeline


def preprocess_audio(input_audio_path, output_json_path, config=None, *, feature_config=None, skip_audio_features=False, speech_style_config=None, skip_speech_style=False, skip_visual_mapping=False, mapping_config=None, alignment_config=None, skip_syllable_alignment=False, allow_alignment_model_download=False):
    config = config or STTConfig()
    audio = Path(input_audio_path).resolve()
    output = Path(output_json_path).resolve()
    if not audio.is_file():
        raise FileNotFoundError(f"Input audio does not exist: {audio.name}")
    if audio == output:
        raise ValueError("Output JSON must not overwrite the input audio")
    if audio.name == "speech_debug.wav":
        raise ValueError("Derive debug analysis from speech_full_timeline.json with make_debug_clip.py; do not transcribe or calibrate the debug clip independently")
    if not skip_speech_style and (speech_style_config is not None or audio.name == "speech_full.wav"):
        from backend.speech_style import SpeechStyleConfig
        speech_style_config = speech_style_config or SpeechStyleConfig.load(Path(__file__).resolve().parents[1] / "config/speech_style.yaml")
        if audio.name != speech_style_config.authoritative_source or skip_audio_features:
            raise ValueError("Speech-style detection requires full-source acoustic analysis")
    try:
        relative_audio = os.path.relpath(audio, output.parent).replace(os.sep, "/")
    except ValueError as error:
        raise ValueError("Keep audio and output JSON on the same drive, under the served repository") from error
    result = transcribe_audio(audio, config)
    timeline = build_timeline(result, quote(relative_audio, safe="/"), config, audio.name)
    if not skip_audio_features:
        from backend.audio_features import AudioFeatureConfig, enrich_timeline, load_audio
        feature_config = feature_config or AudioFeatureConfig.load(Path(__file__).resolve().parents[1] / "config/audio_features.yaml")
        waveform = load_audio(audio, feature_config.sample_rate)
        enrich_timeline(timeline, waveform, feature_config)
        if feature_config.mode == "continuous" and "audio_features" in timeline.metadata:
            with audio.open("rb") as source:
                source_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
            feature_metadata = timeline.metadata.setdefault("audio_features", {})
            feature_metadata["source_audio_sha256"] = source_sha256
            feature_metadata.setdefault("continuous_track", {}).update(source_audio=audio.name, source_audio_sha256=source_sha256,
                                                                          source_sample_rate=waveform.source_sample_rate, source_channels=waveform.source_channels)
    if speech_style_config is not None and not skip_speech_style:
        from backend.speech_style import apply_speech_styles
        apply_speech_styles(timeline, speech_style_config)
        if not skip_visual_mapping:
            from backend.ahn_mapping import apply_visual_mapping
            apply_visual_mapping(timeline, config=mapping_config)
    if not timeline.segments:
        logger.warning("[Timeline] No speech segments found; saved timeline contains no captions")
        timeline.metadata["warnings"].append("No speech segments found")
    data = asdict(timeline)
    if alignment_config is not None and alignment_config.enabled and not skip_syllable_alignment:
        from backend.syllable_alignment import align_timeline
        data, cache = align_timeline(data, audio, alignment_config,
                                    allow_download=allow_alignment_model_download,
                                    cache_path=output.with_name(output.stem.removesuffix('_timeline') + '_syllable_alignment.json'))
        timeline = Timeline.from_dict(data)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.with_name(output.stem.removesuffix('_timeline') + '_syllable_alignment.json').write_text(
            json.dumps(cache, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    Timeline.from_dict(data)
    serialized = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(serialized, encoding="utf-8")
    if "speech_style_analysis" in timeline.metadata:
        from backend.speech_style import save_style_artifacts
        save_style_artifacts(timeline, output)
    if "visual_mapping" in timeline.metadata:
        from backend.ahn_mapping import save_visualization_report
        save_visualization_report(timeline, output)
    logger.info("[Timeline] Saved: %s", output.name)
    return timeline
