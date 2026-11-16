"""Pure visual mappings: pitch -> continuous color, RMS -> equal-width weight bins."""
from __future__ import annotations
import math
from .config import MappingConfig

_DEFAULT = None


def _config(config):
    global _DEFAULT
    if config is not None:
        return config
    if _DEFAULT is None:
        _DEFAULT = MappingConfig.load()
    return _DEFAULT


def pitch_to_color(pitch, min_pitch, median_pitch, max_pitch, *, config=None):
    """Piecewise-linear RGB between low/neutral/high; white when anything is missing."""
    config = _config(config)
    if any(v is None for v in (pitch, min_pitch, median_pitch, max_pitch)):
        return config.neutral_color
    if not all(math.isfinite(v) for v in (pitch, min_pitch, median_pitch, max_pitch)):
        raise ValueError("Mapping inputs must be finite")
    if not min_pitch <= median_pitch <= max_pitch:
        raise ValueError("Pitch range must be ordered")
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
    channels = [round(int(start[i:i + 2], 16) * (1 - fraction) + int(end[i:i + 2], 16) * fraction)
                for i in (1, 3, 5)]
    return "#" + "".join(f"{c:02X}" for c in channels)


def volume_to_font_weight(volume, min_volume, max_volume, *, config=None):
    """Equal-width quarters of [min, max] (not percentiles); 500 if undefined."""
    config = _config(config)
    if any(v is None for v in (volume, min_volume, max_volume)):
        return 500
    if not all(math.isfinite(v) for v in (volume, min_volume, max_volume)):
        raise ValueError("Mapping inputs must be finite")
    if min_volume > max_volume:
        raise ValueError("Volume range must be ordered")
    if min_volume == max_volume:
        return 500
    fraction = max(0.0, min(1.0, (volume - min_volume) / (max_volume - min_volume)))
    return config.font_weights[min(3, int(fraction * 4))]
