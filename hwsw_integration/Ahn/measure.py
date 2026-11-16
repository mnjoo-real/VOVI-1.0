"""Acoustic measurements: RMS and a numpy-only F0 track (no librosa dependency).

The F0 estimator is a normalized-autocorrelation stand-in for the reference YIN
track. RMS gate and periodicity cutoff are provisional, not calibrated values.
Any object with `timestamps`, `f0_hz`, `voiced` arrays can replace PitchTrack.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .config import RATE


@dataclass(frozen=True)
class PitchTrack:
    timestamps: np.ndarray  # frame centers, seconds from utterance start
    f0_hz: np.ndarray
    voiced: np.ndarray


def extract_rms(samples):
    samples = np.asarray(samples, dtype=np.float64)
    return float(np.sqrt(np.mean(np.square(samples)))) if len(samples) else None


def estimate_pitch(samples, silence_rms=0.008, rate=RATE, fmin=60.0, fmax=500.0,
                   frame=1024, hop=160, periodicity=0.6) -> PitchTrack:
    samples = np.asarray(samples, dtype=np.float64)
    empty = np.empty(0)
    if len(samples) < frame:
        return PitchTrack(empty, empty, np.empty(0, dtype=bool))
    lo, hi = int(rate / fmax), min(int(rate / fmin), frame // 2)
    windows = np.lib.stride_tricks.sliding_window_view(samples, frame)[::hop]
    centered = windows - windows.mean(axis=1, keepdims=True)
    spectrum = np.fft.rfft(centered, n=2 * frame, axis=1)
    corr = np.fft.irfft(spectrum * np.conj(spectrum), axis=1)[:, :hi + 1]
    energy = corr[:, 0]
    norm = np.divide(corr, energy[:, None], out=np.zeros_like(corr), where=energy[:, None] > 0)
    lag = lo + np.argmax(norm[:, lo:hi + 1], axis=1)
    peak = norm[np.arange(len(lag)), lag]
    rms = np.sqrt(np.mean(windows ** 2, axis=1))
    f0 = rate / lag
    voiced = (rms > silence_rms) & (peak >= periodicity)
    times = (np.arange(len(f0)) * hop + frame / 2) / rate
    return PitchTrack(times, f0, voiced)


def aggregate_pitch(track, start, end):
    """Median voiced F0 inside [start, end); None when invalid or unvoiced."""
    if not (np.isfinite(start) and np.isfinite(end)) or start < 0 or end <= start:
        return None
    left, right = np.searchsorted(track.timestamps, [start, end], side="left")
    f0 = track.f0_hz[left:right]
    valid = track.voiced[left:right] & np.isfinite(f0) & (f0 > 0)
    return float(np.median(f0[valid])) if valid.any() else None
