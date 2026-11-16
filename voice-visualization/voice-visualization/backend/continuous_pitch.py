"""One pYIN track in the source clock, reusable for arbitrary timed intervals."""
from dataclasses import asdict, dataclass
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from backend.audio_features import AudioFeatureConfig, PitchResult, float_samples, summarize_pitch


@dataclass
class PitchTrack:
    timestamps: np.ndarray
    f0_hz: np.ndarray
    probabilities: np.ndarray
    voiced: np.ndarray
    frame_rms: np.ndarray
    metadata: dict

    def __post_init__(self):
        arrays = (self.timestamps, self.f0_hz, self.probabilities, self.voiced, self.frame_rms)
        if any(np.asarray(a).ndim != 1 or len(a) != len(self.timestamps) for a in arrays):
            raise ValueError("Pitch track requires equally sized one-dimensional arrays")
        if not np.all(np.isfinite(self.timestamps)) or np.any(np.diff(self.timestamps) <= 0):
            raise ValueError("Frame timestamps must be finite and strictly increasing")

    def save(self, path):
        np.savez_compressed(path, timestamps=self.timestamps, f0_hz=self.f0_hz,
                            probabilities=self.probabilities, voiced=self.voiced,
                            frame_rms=self.frame_rms, metadata=json.dumps(self.metadata, sort_keys=True))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(*(data[k].copy() for k in ("timestamps", "f0_hz", "probabilities", "voiced", "frame_rms")),
                       json.loads(str(data["metadata"])))


def extract_continuous_pitch(waveform, sample_rate, config=None):
    """Single full-waveform pYIN call, including its global Viterbi decoding.

    No word-dependent windows, resets, padding, or chunkwise tracker restarts.
    Only complete frames are analyzed. Timestamp = center of a center=False frame.
    """
    config = config or AudioFeatureConfig()
    if sample_rate != config.sample_rate:
        raise ValueError("Pitch sample rate must match analysis configuration")
    samples = float_samples(waveform)
    count = max(0, 1 + (len(samples)-config.frame_size)//config.hop_size)
    starts = np.arange(count, dtype=np.int64)*config.hop_size
    timestamps = (starts + config.frame_size/2)/sample_rate
    # Cumulative energy avoids allocating a full (frames x frame_size) float64 copy.
    energy = np.concatenate(([0.0], np.cumsum(np.square(samples.astype(np.float64)))))
    rms = np.sqrt(np.maximum(0, (energy[starts+config.frame_size]-energy[starts])/config.frame_size))
    if count and np.any(rms > config.silence_rms):
        import librosa
        f0, voiced, probabilities = librosa.pyin(
            samples, sr=sample_rate, fmin=config.fmin_hz, fmax=config.fmax_hz,
            frame_length=config.frame_size, hop_length=config.hop_size,
            n_thresholds=config.n_thresholds, beta_parameters=config.beta_parameters,
            boltzmann_parameter=config.boltzmann_parameter, resolution=config.resolution,
            max_transition_rate=config.max_transition_rate, switch_prob=config.switch_prob,
            no_trough_prob=config.no_trough_prob, fill_na=np.nan, center=False)
    else:
        f0 = np.full(count, np.nan); voiced = np.zeros(count, dtype=bool); probabilities = np.zeros(count)
    reliable = (voiced & np.isfinite(f0) & (f0 >= config.fmin_hz) & (f0 <= config.fmax_hz)
                & (probabilities >= config.voiced_probability_min) & (rms > config.silence_rms))
    metadata = {**asdict(config), "mode": "continuous", "backend_version": version("librosa"),
                "timestamp_convention": "source seconds; (frame_start_sample + frame_size/2) / sample_rate",
                "center": False, "padding_seconds": 0, "aggregation": "frame center belongs to [start,end); median reliable voiced F0",
                "reliability": "pYIN voiced AND finite in bounds AND probability >= configured minimum AND frame RMS > silence_rms",
                "sample_count": len(samples), "frame_count": count,
                "waveform_sha256": hashlib.sha256(samples.tobytes()).hexdigest(),
                "tracker_calls": 1 if count and np.any(rms > config.silence_rms) else 0,
                "npz_arrays": "timestamps float64, f0_hz (NaN unavailable), probabilities, voiced boolean reliability mask, frame_rms"}
    return PitchTrack(timestamps, f0, probabilities, reliable, rms, metadata)


def aggregate_pitch(track, start, end):
    if not np.isfinite(start) or not np.isfinite(end) or start < 0 or end <= start:
        return PitchResult(None, 0, 0, 0, "invalid_interval")
    left, right = np.searchsorted(track.timestamps, [start, end], side="left")
    valid = track.voiced[left:right] & np.isfinite(track.f0_hz[left:right]) & (track.f0_hz[left:right] > 0)
    count = int(valid.sum()); total = int(right-left)
    return PitchResult(float(np.median(track.f0_hz[left:right][valid])) if count else None,
                       count/total if total else 0, total, count,
                       "voiced" if count else "unvoiced" if total else "too_short")


def validate_track_cache(track, config, source_sha256):
    """Reject mismatched clock/config or unreliable cache data before production use."""
    metadata = track.metadata
    settings = json.loads(json.dumps(asdict(config)))
    for key,value in settings.items():
        if key != "mode" and metadata.get(key) != value:
            raise ValueError(f"Continuous cache configuration mismatch: {key}")
    if metadata.get("mode") != "continuous" or metadata.get("source_audio_sha256") != source_sha256:
        raise ValueError("Continuous cache source/mode mismatch")
    if metadata.get("backend_version") != version("librosa") or metadata.get("center") is not False or metadata.get("padding_seconds") != 0:
        raise ValueError("Continuous cache backend or timing policy mismatch")
    sample_count = metadata.get("sample_count")
    if type(sample_count) is not int or sample_count < 0: raise ValueError("Invalid cache sample count")
    frames = max(0,1+(sample_count-config.frame_size)//config.hop_size)
    if frames != len(track.timestamps) or metadata.get("frame_count") != frames: raise ValueError("Invalid cache frame count")
    expected = (np.arange(frames)*config.hop_size+config.frame_size/2)/config.sample_rate
    if not np.allclose(track.timestamps,expected,rtol=0,atol=1e-12): raise ValueError("Cache frame clock mismatch")
    if track.voiced.dtype.kind != "b" or not np.all(np.isfinite(track.probabilities)) or np.any((track.probabilities<0)|(track.probabilities>1)):
        raise ValueError("Invalid cache voicing probabilities/mask")
    if not np.all(np.isfinite(track.frame_rms)) or np.any(track.frame_rms<0): raise ValueError("Invalid cache RMS evidence")
    reliable = np.isfinite(track.f0_hz)&(track.f0_hz>=config.fmin_hz)&(track.f0_hz<=config.fmax_hz)&(track.probabilities>=config.voiced_probability_min)&(track.frame_rms>config.silence_rms)
    if np.any(track.voiced & ~reliable): raise ValueError("Cache contains unreliable voiced frames")
    if not metadata.get("timestamp_convention") or not metadata.get("aggregation") or not metadata.get("reliability"):
        raise ValueError("Cache timing/reliability provenance missing")
    return True
