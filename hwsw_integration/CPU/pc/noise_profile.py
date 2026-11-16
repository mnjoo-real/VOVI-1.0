"""Per-location noise profile for the energy direction estimator.

Built from one NOISE recording (MIC/noise_profile.py): per-mic noise power, which the estimator
subtracts, and a silence floor = MULTIPLIER x the 95th-percentile RMS of what is left of the noise
after that subtraction. On the 2026-10 recordings this kept 93-100 % of speech windows active and
0 % of noise windows; a fixed floor that ignores the noise left half of the quiet speech UNKNOWN.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .direction import MIC_PAIRS

MULTIPLIER = 2.0


def build(window_powers, multiplier: float = MULTIPLIER) -> dict:
    """window_powers: [windows, 4] gain-applied, high-passed mean squares (MIC1..MIC4)."""
    powers = np.asarray(window_powers, dtype=np.float64)
    if powers.ndim != 2 or powers.shape[1] != 4 or len(powers) < 5:
        raise ValueError("need at least 5 windows of 4 microphone powers")
    if not np.all(np.isfinite(powers)) or np.any(powers < 0):
        raise ValueError("microphone powers must be finite and nonnegative")
    noise = np.median(powers, axis=0)
    residual = np.maximum(powers - noise, 0)
    # One floor per microphone combination: a single mic is not averaged, so its residual is noisier.
    floors, residual_rms = {}, {}
    for name, (left, right) in MIC_PAIRS.items():
        side = np.maximum(residual[:, [m - 1 for m in left]].mean(axis=1),
                          residual[:, [m - 1 for m in right]].mean(axis=1))
        residual_rms[name] = math.sqrt(float(np.percentile(side, 95)))
        floors[name] = multiplier * residual_rms[name]
    return {"noise_power": [float(p) for p in noise], "floor": floors["all"], "floors": floors,
            "residual_rms_p95": residual_rms["all"], "residual_rms_p95_by_mics": residual_rms,
            "multiplier": multiplier, "windows": len(powers)}


def floor_for(profile: dict, mics: str) -> float:
    """Silence floor for a microphone combination (profiles made before 'floors' existed: 'floor')."""
    return float(profile.get("floors", {}).get(mics, profile["floor"]))


def load(path, highpass_hz: float | None = None, gains=None) -> dict:
    """Read a profile and refuse it when it was measured with another filter or gains."""
    profile = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("floor", "noise_power", "highpass_hz", "gains"):
        if key not in profile:
            raise ValueError(f"noise profile {path} lacks '{key}'")
    if highpass_hz is not None and not math.isclose(profile["highpass_hz"], highpass_hz):
        raise ValueError(f"noise profile was measured with a {profile['highpass_hz']:g} Hz high-pass, "
                         f"not {highpass_hz:g} Hz; record a new NOISE trial")
    if gains is not None and not np.allclose(profile["gains"], gains):
        raise ValueError(f"noise profile was measured with gains {profile['gains']}, not {list(gains)}")
    return profile
