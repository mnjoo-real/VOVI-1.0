"""Raw acoustic measurements over generic time intervals; no style detection."""
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib.metadata import version
import logging
import math
from pathlib import Path

import numpy as np

from backend.schemas import AcousticFeatures, Normalization, PitchRange, SummaryStatistics, VolumeRange

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AudioFeatureConfig:
    mode: str = "isolated"
    sample_rate: int = 16000
    pitch_backend: str = "librosa_pyin"
    fmin_hz: float = 65.0
    fmax_hz: float = 600.0
    frame_size: int = 1024
    hop_size: int = 160
    voiced_probability_min: float = 0.5
    silence_rms: float = 0.0
    n_thresholds: int = 100
    beta_parameters: tuple = (2, 18)
    boltzmann_parameter: float = 2.0
    resolution: float = 0.1
    max_transition_rate: float = 35.92
    switch_prob: float = 0.01
    no_trough_prob: float = 0.01

    def __post_init__(self):
        if self.mode not in ("isolated", "continuous"):
            raise ValueError("Pitch mode must be isolated or continuous")
        for name in ("sample_rate", "frame_size", "hop_size", "n_thresholds"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.pitch_backend != "librosa_pyin":
            raise ValueError("Supported pitch backend is librosa_pyin; no silent backend substitution")
        if not 0 < self.fmin_hz < self.fmax_hz < self.sample_rate / 2:
            raise ValueError("F0 bounds must be positive, ordered, and below Nyquist")
        if self.frame_size < 2 * self.sample_rate / self.fmin_hz or self.hop_size > self.frame_size:
            raise ValueError("Frame must cover at least two periods of fmin; hop must not exceed frame")
        for name in ("voiced_probability_min", "switch_prob", "no_trough_prob"):
            if not math.isfinite(getattr(self, name)) or not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        for name in ("boltzmann_parameter", "max_transition_rate", "resolution"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.resolution >= 1 or not math.isfinite(self.silence_rms) or self.silence_rms < 0:
            raise ValueError("Invalid resolution or silence RMS")
        if len(self.beta_parameters) != 2 or any(not math.isfinite(x) or x <= 0 for x in self.beta_parameters):
            raise ValueError("beta_parameters must contain two positive finite values")

    @classmethod
    def load(cls, path):
        import yaml
        with Path(path).open(encoding="utf-8") as source:
            values = yaml.safe_load(source)
        if not isinstance(values, dict):
            raise ValueError("Audio feature configuration must be a YAML mapping")
        try:
            if "beta_parameters" in values:
                values["beta_parameters"] = tuple(values["beta_parameters"])
            return cls(**values)
        except TypeError as error:
            raise ValueError(f"Invalid audio feature configuration: {error}") from error


@dataclass
class AudioData:
    waveform: np.ndarray
    sample_rate: int
    source_sample_rate: int
    source_channels: int


@dataclass
class PitchResult:
    f0_hz: float | None
    voiced_fraction: float
    frame_count: int
    voiced_frame_count: int
    status: str


def load_audio(path, sample_rate=16000):
    """One decode, float planar conversion, resampling, equal-channel mean downmix."""
    import av
    chunks = []
    with av.open(str(path), mode="r") as container:
        if not container.streams.audio:
            raise ValueError("Source contains no audio stream")
        stream = container.streams.audio[0]
        source_rate = stream.codec_context.sample_rate
        source_channels = len(stream.codec_context.layout.channels)
        resampler = av.AudioResampler(format="fltp", layout=stream.codec_context.layout, rate=sample_rate)
        for frame in container.decode(stream):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().mean(axis=0, dtype=np.float64))
        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray().mean(axis=0, dtype=np.float64))
    waveform = np.concatenate(chunks).astype(np.float32) if chunks else np.empty(0, dtype=np.float32)
    logger.info("[Audio] Loaded: %d Hz, %.3f s", sample_rate, len(waveform) / sample_rate)
    return AudioData(waveform, sample_rate, source_rate, source_channels)


def float_samples(waveform):
    samples = np.asarray(waveform)
    if samples.ndim != 1 or samples.dtype.kind != "f" or not np.all(np.isfinite(samples)):
        raise ValueError("Waveform must contain finite mono floating-point samples")
    return samples


def extract_duration(start, end):
    if not math.isfinite(start) or not math.isfinite(end) or end < start:
        raise ValueError("Duration requires finite timestamps with end >= start")
    return end - start


def slice_audio(waveform, sample_rate, start, end):
    samples = float_samples(waveform)
    if sample_rate <= 0 or not math.isfinite(start) or not math.isfinite(end) or end <= start:
        raise ValueError("Audio interval requires end > start and a positive sample rate")
    first = max(0, min(len(samples), round(start * sample_rate)))
    last = max(0, min(len(samples), round(end * sample_rate)))
    if last <= first:
        raise ValueError("Audio interval contains no usable samples")
    return samples[first:last]


def extract_rms(waveform):
    samples = float_samples(waveform).astype(np.float64, copy=False)
    return float(np.sqrt(np.mean(np.square(samples)))) if len(samples) else None


def summarize_pitch(f0, voiced, probabilities, frame_rms, config):
    """Reject invalid estimates rather than clamping them into the valid F0 range."""
    f0 = np.asarray(f0, dtype=np.float64)
    valid = (np.asarray(voiced, dtype=bool) & np.isfinite(f0)
             & (f0 >= config.fmin_hz) & (f0 <= config.fmax_hz)
             & (np.asarray(probabilities) >= config.voiced_probability_min)
             & (np.asarray(frame_rms) > config.silence_rms))
    count = int(np.sum(valid))
    frames = len(f0)
    return PitchResult(float(np.median(f0[valid])) if count else None,
                       count / frames if frames else 0.0, frames, count,
                       "voiced" if count else "unvoiced")


def extract_pitch(waveform, sample_rate, config=None):
    config = config or AudioFeatureConfig()
    if sample_rate != config.sample_rate:
        raise ValueError("Pitch sample rate must match analysis configuration")
    samples = float_samples(waveform)
    if len(samples) < config.frame_size:
        return PitchResult(None, 0.0, 0, 0, "too_short")
    frames = np.lib.stride_tricks.sliding_window_view(samples, config.frame_size)[::config.hop_size]
    frame_rms = np.sqrt(np.mean(np.square(frames.astype(np.float64)), axis=1))
    if not np.any(frame_rms > config.silence_rms):
        return PitchResult(None, 0.0, len(frames), 0, "unvoiced")
    import librosa
    f0, voiced, probabilities = librosa.pyin(
        samples, sr=sample_rate, fmin=config.fmin_hz, fmax=config.fmax_hz,
        frame_length=config.frame_size, hop_length=config.hop_size,
        n_thresholds=config.n_thresholds, beta_parameters=config.beta_parameters,
        boltzmann_parameter=config.boltzmann_parameter, resolution=config.resolution,
        max_transition_rate=config.max_transition_rate, switch_prob=config.switch_prob,
        no_trough_prob=config.no_trough_prob, fill_na=np.nan, center=False,
    )
    return summarize_pitch(f0, voiced, probabilities, frame_rms, config)


def extract_interval_features(waveform, sample_rate, start, end, config=None):
    config = config or AudioFeatureConfig()
    try:
        samples = slice_audio(waveform, sample_rate, start, end)
    except ValueError:
        return AcousticFeatures(status="invalid_interval")
    rms = extract_rms(samples)
    pitch = extract_pitch(samples, sample_rate, config)
    return AcousticFeatures(rms, pitch.f0_hz, pitch.voiced_fraction,
                            pitch.frame_count, pitch.voiced_frame_count, pitch.status)


def descriptive_statistics(values):
    valid = [float(x) for x in values if x is not None and math.isfinite(x)]
    if not valid:
        return SummaryStatistics(None, None, None, valid_count=0)
    return SummaryStatistics(min(valid), float(np.median(valid)), max(valid), valid_count=len(valid))


def recording_statistics(words, config):
    valid_words = [w for w in words if w.acoustic and w.acoustic.rms is not None and w.timing_source == "word"]
    pitch = descriptive_statistics(w.acoustic.f0_hz for w in valid_words
                                   if w.acoustic.f0_hz is not None and config.fmin_hz <= w.acoustic.f0_hz <= config.fmax_hz)
    rms = descriptive_statistics(w.acoustic.rms for w in valid_words)
    return Normalization(PitchRange(**asdict(pitch)), VolumeRange(rms.min, rms.max, rms.median, rms.valid_count),
                         descriptive_statistics(w.end - w.start for w in valid_words),
                         descriptive_statistics(w.pause_before for w in valid_words))


def enrich_timeline(timeline, audio, config):
    """Measure an already-built timeline without ASR, transcript edits, or visual mapping."""
    words = [w for segment in timeline.segments for w in segment.words]
    logger.info("[Features] Analyzing %d words", len(words))
    warnings = []
    track = None
    if config.mode == "continuous":
        from backend.continuous_pitch import extract_continuous_pitch
        track = extract_continuous_pitch(audio.waveform, audio.sample_rate, config)
    for word in words:
        word.duration = extract_duration(word.start, word.end)
        if word.timing_source != "word":
            word.acoustic = AcousticFeatures(status="segment_fallback")
        else:
            try:
                if track is None:
                    word.acoustic = extract_interval_features(audio.waveform, audio.sample_rate, word.start, word.end, config)
                else:
                    from backend.continuous_pitch import aggregate_pitch
                    rms = extract_rms(slice_audio(audio.waveform, audio.sample_rate, word.start, word.end))
                    pitch = aggregate_pitch(track, word.start, word.end)
                    word.acoustic = AcousticFeatures(rms, pitch.f0_hz, pitch.voiced_fraction,
                                                     pitch.frame_count, pitch.voiced_frame_count, pitch.status)
            except (ValueError, FloatingPointError) as error:
                try:
                    rms = extract_rms(slice_audio(audio.waveform, audio.sample_rate, word.start, word.end))
                except ValueError:
                    rms = None
                word.acoustic = AcousticFeatures(rms=rms, status="pitch_error")
                warnings.append(f"{word.id}: pitch estimator failed ({error})")
        if word.acoustic.status in ("invalid_interval", "too_short", "segment_fallback"):
            warnings.append(f"{word.id}: {word.acoustic.status}; F0 unavailable")
        if word.start < 0 or word.end > len(audio.waveform) / audio.sample_rate:
            warnings.append(f"{word.id}: audio sample bounds clipped; duration retains canonical timestamps")
    for warning in warnings:
        logger.warning("[Features] %s", warning)
    timeline.normalization = recording_statistics(words, config)
    analysis_metadata = {
        **asdict(config), "backend_version": version("librosa"),
        "analyzed_at": datetime.now(timezone.utc).isoformat(),
        "beta_parameters": list(config.beta_parameters),
        "numpy_version": version("numpy"), "decoder": "PyAV", "decoder_version": version("av"),
        "source_sample_rate": audio.source_sample_rate, "source_channels": audio.source_channels,
        "decoded_analysis_duration": len(audio.waveform) / audio.sample_rate,
        "mono_conversion": "arithmetic mean of all channels after float conversion and resampling",
        "representative_f0": "median of reliable voiced frames within each interval",
        "voiced_fraction_definition": "reliable voiced frames / complete frames; zero if no complete frames",
        "center": False, "padding": "none", "sample_index_rule": "round(seconds * sample_rate), clipped",
        "summary_population": "valid canonical word intervals; duration and gap in seconds, volume is raw RMS",
        "summary_weighting": "one value per valid word; no duration or frame weighting",
    }
    timeline.metadata["audio_features"] = analysis_metadata
    timeline.metadata["production_pitch_mode"] = config.mode
    if track is not None:
        analysis_metadata["continuous_track"] = track.metadata
        analysis_metadata["sample_index_rule"] = "RMS: round(seconds * sample_rate), clipped; F0: source frame center belongs to [start,end)"
        analysis_metadata["representative_f0"] = "median reliable voiced frames from one continuous full-source track"
        analysis_metadata["voiced_fraction_definition"] = "reliable voiced frame centers / all frame centers in interval; zero for no centers"
    timeline.metadata.setdefault("warnings", []).extend(warnings)
    logger.info("[Features] RMS and pitch extraction complete; Valid F0: %d/%d words",
                timeline.normalization.pitch.valid_count, len(words))
    return timeline
