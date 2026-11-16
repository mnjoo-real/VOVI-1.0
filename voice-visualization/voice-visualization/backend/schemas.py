"""Canonical timeline v0.1. Times are seconds; ranges are half-open."""
from dataclasses import dataclass, field
import json
import math
import re


def timing(start, end):
    if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end < start:
        raise ValueError("Timing must be finite, nonnegative, with end >= start")


@dataclass
class Style:
    emphasis: bool = False
    extension: bool = False
    pause_before: bool = False


@dataclass
class Visual:
    color: str = "#FFFFFF"
    font_weight: int = 500

    def __post_init__(self):
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", self.color):
            raise ValueError("Color must be a six-digit hex color")
        if self.font_weight not in (300, 500, 700, 900):
            raise ValueError("Unsupported font weight")


@dataclass
class MappedVisual(Visual):
    extension_marker: str | None = None
    emphasis_marker: str | None = None
    pause_before_marker: str | None = None

    def __post_init__(self):
        super().__post_init__()
        for marker in (self.extension_marker, self.emphasis_marker, self.pause_before_marker):
            if marker is not None and (not isinstance(marker, str) or not marker):
                raise ValueError("Visual markers must be nonempty strings or null")


def visual_from_dict(data):
    visual_class = MappedVisual if any(k.endswith("_marker") for k in data) else Visual
    return visual_class(**data)


@dataclass
class AcousticFeatures:
    rms: float | None = None
    f0_hz: float | None = None
    voiced_fraction: float = 0.0
    frame_count: int = 0
    voiced_frame_count: int = 0
    status: str = "invalid_interval"

    def __post_init__(self):
        if self.rms is not None and (not math.isfinite(self.rms) or self.rms < 0):
            raise ValueError("RMS must be finite and nonnegative, or null")
        if self.f0_hz is not None and (not math.isfinite(self.f0_hz) or self.f0_hz <= 0):
            raise ValueError("Voiced F0 must be finite and positive, or null")
        if not math.isfinite(self.voiced_fraction) or not 0 <= self.voiced_fraction <= 1:
            raise ValueError("Voiced fraction must be between zero and one")
        if type(self.frame_count) is not int or type(self.voiced_frame_count) is not int or not 0 <= self.voiced_frame_count <= self.frame_count:
            raise ValueError("Invalid pitch frame counts")
        expected = self.voiced_frame_count / self.frame_count if self.frame_count else 0
        if not math.isclose(self.voiced_fraction, expected, abs_tol=1e-9):
            raise ValueError("Voiced fraction must agree with frame counts")
        if (self.f0_hz is not None) != (self.voiced_frame_count > 0):
            raise ValueError("F0 must agree with voiced frame availability")
        if self.status not in ("voiced", "unvoiced", "too_short", "invalid_interval", "pitch_error", "segment_fallback"):
            raise ValueError("Unknown acoustic status")


def duration_value(start, end, supplied):
    expected = end - start
    if supplied is not None and (not math.isfinite(supplied) or not math.isclose(supplied, expected, abs_tol=1e-9)):
        raise ValueError("Duration must equal end - start")
    return expected


@dataclass
class DerivedFeatures:
    korean_syllable_count: int = 0
    duration_per_syllable: float | None = None
    extension_available: bool = False

    def __post_init__(self):
        if type(self.korean_syllable_count) is not int or self.korean_syllable_count < 0:
            raise ValueError("Korean syllable count must be a nonnegative integer")
        if self.extension_available:
            if self.korean_syllable_count == 0 or self.duration_per_syllable is None or not math.isfinite(self.duration_per_syllable) or self.duration_per_syllable <= 0:
                raise ValueError("Available extension proxy requires positive duration and syllable count")
        elif self.duration_per_syllable is not None:
            raise ValueError("Unavailable extension proxy must be null")


def validate_derived_duration(derived, duration):
    if derived is not None and derived.extension_available:
        expected = duration / derived.korean_syllable_count
        if not math.isclose(derived.duration_per_syllable, expected, abs_tol=1e-9):
            raise ValueError("Duration-per-syllable must agree with canonical duration and syllable count")


@dataclass
class Unit:
    text: str
    start: float
    end: float
    pitch: float | None = None
    volume: float | None = None
    visual: Visual | None = None
    style: Style = field(default_factory=Style)
    acoustic: AcousticFeatures | None = None
    duration: float | None = None
    derived: DerivedFeatures | None = None

    def __post_init__(self):
        timing(self.start, self.end)
        self.duration = duration_value(self.start, self.end, self.duration)
        validate_derived_duration(self.derived, self.duration)


@dataclass
class AlignmentUnit:
    """Milestone 6 data-only unit. Scores are provider evidence, never confidence."""
    id: str
    text: str
    unit_type: str
    canonical_position: int
    alignable: bool
    start: float | None
    end: float | None
    alignment: dict

    def __post_init__(self):
        if self.unit_type not in ('hangul_syllable', 'other_grapheme', 'punctuation', 'separator'):
            raise ValueError('Unknown alignment unit type')
        if type(self.alignable) is not bool:
            raise ValueError('Unit alignability must be boolean')
        if not self.text or type(self.canonical_position) is not int or self.canonical_position < 0:
            raise ValueError('Invalid canonical unit position')
        if self.unit_type == 'hangul_syllable' and not (len(self.text) == 1 and '\uac00' <= self.text <= '\ud7a3'):
            raise ValueError('Hangul unit must be one precomposed syllable block')
        status = self.alignment.get('status')
        if status not in ('aligned', 'unaligned', 'non_alignable'):
            raise ValueError('Invalid alignment status')
        if status == 'aligned':
            timing(self.start, self.end)
            if not self.alignable or self.end <= self.start:
                raise ValueError('Aligned unit needs a positive measured interval')
        elif self.start is not None or self.end is not None:
            raise ValueError('Unavailable alignment must have null timing')
        if (status == 'non_alignable') == self.alignable:
            raise ValueError('Alignment status disagrees with alignability')
        score = self.alignment.get('score')
        if score is not None and (not math.isfinite(score) or not 0 <= score <= 1):
            raise ValueError('Invalid provider posterior score')


@dataclass
class Word:
    id: str
    text: str
    start: float
    end: float
    pause_before: float | None = None
    style: Style = field(default_factory=Style)
    visual: Visual = field(default_factory=Visual)
    units: list[Unit | AlignmentUnit] = field(default_factory=list)
    separator: str | None = None
    timing_source: str = "word"
    acoustic: AcousticFeatures | None = None
    duration: float | None = None
    derived: DerivedFeatures | None = None
    overlap_before: float | None = None

    def __post_init__(self):
        timing(self.start, self.end)
        self.duration = duration_value(self.start, self.end, self.duration)
        validate_derived_duration(self.derived, self.duration)
        if self.separator is not None and (not isinstance(self.separator, str) or self.separator.strip()):
            raise ValueError("Word separator must contain only whitespace")
        if self.timing_source not in ("word", "segment_fallback"):
            raise ValueError("Unsupported word timing source")
        if self.pause_before is not None and (not math.isfinite(self.pause_before) or self.pause_before < 0):
            raise ValueError("Pause duration must be finite and nonnegative")
        if self.overlap_before is not None and (not math.isfinite(self.overlap_before) or self.overlap_before <= 0 or self.pause_before != 0):
            raise ValueError("Overlap must be positive and accompanied by a zero silence gap")
        if any(isinstance(u, AlignmentUnit) for u in self.units):
            if not all(isinstance(u, AlignmentUnit) for u in self.units):
                raise ValueError('Cannot mix legacy visual units and alignment units')
            cursor = 0
            for unit in self.units:
                if unit.canonical_position != cursor or unit.id != f'{self.id}_u{cursor:03d}':
                    raise ValueError('Alignment units must preserve canonical positions and IDs')
                cursor += len(unit.text)
        else:
            validate_children(self, self.units)
        if self.units and "".join(u.text for u in self.units) != self.text:
            raise ValueError("Units must preserve word text")


@dataclass
class Segment:
    id: str
    start: float
    end: float
    text: str
    words: list[Word]

    def __post_init__(self):
        timing(self.start, self.end)
        validate_children(self, self.words)
        reconstructed = "".join(
            (w.separator if w.separator is not None else (" " if index else "")) + w.text
            for index, w in enumerate(self.words)
        )
        if reconstructed != self.text:
            raise ValueError("Word text must reconstruct segment transcript")


def validate_children(parent, children):
    previous_end = parent.start
    for child in children:
        if child.start < previous_end or child.end > parent.end:
            raise ValueError("Children must be ordered, nonoverlapping, and inside parent")
        previous_end = child.end


@dataclass
class Audio:
    src: str
    duration: float

    def __post_init__(self):
        timing(0, self.duration)


@dataclass
class SummaryStatistics:
    min: float | None
    median: float | None
    max: float | None
    valid_count: int | None = None

    def __post_init__(self):
        if self.valid_count is not None and (type(self.valid_count) is not int or self.valid_count < 0):
            raise ValueError("Statistic count must be a nonnegative integer")
        if self.min is self.median is self.max is None and self.valid_count == 0:
            return
        if not all(x is not None and math.isfinite(x) for x in (self.min, self.median, self.max)) or not self.min <= self.median <= self.max:
            raise ValueError("Statistics must be finite and ordered")
        if self.valid_count is not None and self.valid_count <= 0:
            raise ValueError("Nonempty statistics require a positive valid count")


class PitchRange(SummaryStatistics):
    """Descriptive F0 values in Hz; preserves the legacy pitch schema name."""


@dataclass
class VolumeRange:
    min: float | None
    max: float | None
    median: float | None = None
    valid_count: int | None = None

    def __post_init__(self):
        if self.valid_count is not None and (type(self.valid_count) is not int or self.valid_count < 0):
            raise ValueError("Statistic count must be a nonnegative integer")
        if self.min is self.max is self.median is None and self.valid_count == 0:
            return
        if not all(x is not None and math.isfinite(x) for x in (self.min, self.max)) or self.min > self.max:
            raise ValueError("Volume normalization must be finite and ordered")
        if self.median is not None and (not math.isfinite(self.median) or not self.min <= self.median <= self.max):
            raise ValueError("RMS median must be within its range")
        if self.valid_count is not None and self.valid_count <= 0:
            raise ValueError("Nonempty statistics require a positive valid count")


@dataclass
class Normalization:
    pitch: PitchRange | None
    volume: VolumeRange | None
    duration: SummaryStatistics | None = None
    gap: SummaryStatistics | None = None


@dataclass
class Timeline:
    version: str
    audio: Audio
    normalization: Normalization
    segments: list[Segment]
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.version != "0.1":
            raise ValueError("Unsupported timeline version")
        previous_end = 0
        ids = []
        for segment in self.segments:
            if segment.start < previous_end or segment.end > self.audio.duration:
                raise ValueError("Segments must be ordered and within audio duration")
            previous_end = segment.end
            ids.extend([segment.id] + [w.id for w in segment.words])
        if len(ids) != len(set(ids)):
            raise ValueError("Segment and word IDs must be unique")

    @classmethod
    def from_dict(cls, data):
        try:
            segments = []
            for segment in data["segments"]:
                words = []
                for word in segment["words"]:
                    units = [AlignmentUnit(**u) if 'unit_type' in u else Unit(**{**u, "visual": visual_from_dict(u["visual"]) if u.get("visual") else None, "style": Style(**u.get("style", {})), "acoustic": AcousticFeatures(**u["acoustic"]) if u.get("acoustic") else None, "derived": DerivedFeatures(**u["derived"]) if u.get("derived") else None}) for u in word.get("units", [])]
                    words.append(Word(**{**word, "style": Style(**word.get("style", {})), "visual": visual_from_dict(word.get("visual", {})), "units": units, "acoustic": AcousticFeatures(**word["acoustic"]) if word.get("acoustic") else None, "derived": DerivedFeatures(**word["derived"]) if word.get("derived") else None}))
                segments.append(Segment(**{**segment, "words": words}))
            norm = data["normalization"]
            normalization = Normalization(
                PitchRange(**norm["pitch"]) if norm["pitch"] is not None else None,
                VolumeRange(**norm["volume"]) if norm["volume"] is not None else None,
                SummaryStatistics(**norm["duration"]) if norm.get("duration") is not None else None,
                SummaryStatistics(**norm["gap"]) if norm.get("gap") is not None else None,
            )
            return cls(data["version"], Audio(**data["audio"]), normalization, segments, data.get("metadata", {}))
        except (KeyError, TypeError) as error:
            raise ValueError(f"Malformed timeline: {error}") from error

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as source:
            return cls.from_dict(json.load(source))
