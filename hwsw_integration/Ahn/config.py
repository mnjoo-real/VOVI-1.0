"""Typed loaders for config/live.yaml and config/ahn.yaml."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import re
import yaml

CONFIG_DIR = Path(__file__).resolve().parent / "config"
RATE = 16000


@dataclass(frozen=True)
class LiveConfig:
    silence_rms: float = 0.008
    history_units: int = 2000
    warmup_units: int = 20
    extension_quantile: float = 0.95
    emphasis_quantile: float = 0.90
    pause_quantile: float = 0.90

    def __post_init__(self):
        if not 0 <= self.silence_rms < 1:
            raise ValueError("Invalid live silence_rms")
        if not 1 <= self.warmup_units <= self.history_units <= 10000:
            raise ValueError("Invalid live statistics capacity")
        if any(not 0 <= q <= 1 for q in (self.extension_quantile, self.emphasis_quantile,
                                         self.pause_quantile)):
            raise ValueError("Invalid detection quantiles")

    @classmethod
    def load(cls, path=None):
        data = yaml.safe_load(Path(path or CONFIG_DIR / "live.yaml").read_text(encoding="utf-8"))
        return cls(**data)


@dataclass(frozen=True)
class MappingConfig:
    low_color: str = "#83BF9A"
    neutral_color: str = "#FFFFFF"
    high_color: str = "#D35634"
    font_weights: tuple = (300, 500, 700, 900)
    extension: str = "~"
    emphasis: str = "!"
    pause_before: str = "…"

    def __post_init__(self):
        for color in (self.low_color, self.neutral_color, self.high_color):
            if not re.fullmatch(r"#[0-9A-Fa-f]{6}", color):
                raise ValueError("Mapping colors must be six-digit hex colors")
        if tuple(self.font_weights) != (300, 500, 700, 900):
            raise ValueError("Mapping requires weights 300, 500, 700, 900")
        if not all((self.extension, self.emphasis, self.pause_before)):
            raise ValueError("Mapping requires three nonempty markers")

    @classmethod
    def load(cls, path=None):
        data = yaml.safe_load(Path(path or CONFIG_DIR / "ahn.yaml").read_text(encoding="utf-8"))
        try:
            pitch, punct = data["pitch_mapping"], data["punctuation"]
            return cls(pitch["low_color"], pitch["neutral_color"], pitch["high_color"],
                       tuple(data["volume_mapping"]["font_weights"]),
                       punct["extension"], punct["emphasis"], punct["pause_before"])
        except (KeyError, TypeError) as error:
            raise ValueError(f"Malformed Ahn mapping configuration: {error}") from error
