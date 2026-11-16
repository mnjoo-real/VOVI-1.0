"""Single-pass ASR adapter. Library-specific objects never leave this module."""
from dataclasses import dataclass, field
import logging
import math
from pathlib import Path

from backend.schemas import timing

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class STTConfig:
    model: str = "small"
    language: str | None = "ko"
    device: str = "cpu"
    compute_type: str = "int8"
    beam_size: int = 5
    word_timestamps: bool = True
    timing_tolerance_seconds: float = 0.000001

    def __post_init__(self):
        if not isinstance(self.model, str) or not self.model:
            raise ValueError("STT model must be a nonempty name or local model path")
        if self.language is not None and (not isinstance(self.language, str) or not self.language):
            raise ValueError("Language must be a language code or null for detection")
        if self.device not in ("cpu", "cuda", "auto"):
            raise ValueError("Device must be cpu, cuda, or auto")
        if not isinstance(self.compute_type, str) or not self.compute_type:
            raise ValueError("Compute type must be a nonempty CTranslate2 compute type")
        if type(self.beam_size) is not int or self.beam_size < 1:
            raise ValueError("beam_size must be a positive integer")
        if self.word_timestamps is not True:
            raise ValueError("Milestone 2 requires word_timestamps: true")
        if not math.isfinite(self.timing_tolerance_seconds) or self.timing_tolerance_seconds < 0:
            raise ValueError("Timing tolerance must be finite and nonnegative")

    @classmethod
    def load(cls, path):
        try:
            import yaml
        except ImportError as error:
            raise RuntimeError("Install requirements.txt before loading STT configuration") from error
        with Path(path).open(encoding="utf-8") as source:
            values = yaml.safe_load(source)
        if not isinstance(values, dict):
            raise ValueError("STT configuration must be a YAML mapping")
        try:
            return cls(**values)
        except TypeError as error:
            raise ValueError(f"Invalid STT configuration: {error}") from error


@dataclass
class ASRWord:
    text: str
    start: float | None
    end: float | None
    probability: float | None = None


@dataclass
class ASRSegment:
    text: str
    start: float
    end: float
    words: list[ASRWord] = field(default_factory=list)


@dataclass
class ASRResult:
    language: str
    language_probability: float
    duration: float
    segments: list[ASRSegment]
    warnings: list[str] = field(default_factory=list)


def normalize_result(segments, info):
    """Consume the lazy engine iterator once; retain invalid words for explicit fallback."""
    normalized = []
    warnings = []
    timing(0, info.duration)
    for index, segment in enumerate(segments, 1):
        timing(segment.start, segment.end)
        text = segment.text.strip()
        if not text:
            continue
        words = []
        for word_index, word in enumerate(segment.words or [], 1):
            if not word.word.strip():
                continue
            start, end = getattr(word, "start", None), getattr(word, "end", None)
            try:
                timing(start, end)
            except (ValueError, TypeError):
                message = f"Segment {index}, word {word_index}: invalid or missing word timing"
                warnings.append(message)
                logger.warning("[ASR] %s", message)
                start = end = None
            words.append(ASRWord(word.word, start, end, getattr(word, "probability", None)))
        normalized.append(ASRSegment(text, segment.start, segment.end, words))
    return ASRResult(info.language, info.language_probability, info.duration, normalized, warnings)


def transcribe_audio(audio_path, config):
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file does not exist: {path.name}")
    try:
        from faster_whisper import WhisperModel
    except ImportError as error:
        raise RuntimeError("faster-whisper is unavailable. Run python -m pip install -r requirements.txt") from error
    logger.info("[ASR] Loading model: %s (%s, %s)", config.model, config.device, config.compute_type)
    model = WhisperModel(config.model, device=config.device, compute_type=config.compute_type)
    logger.info("[ASR] Transcribing: %s", path.name)
    # info.duration is the full decoded media duration, before any silence filtering.
    segments, info = model.transcribe(
        str(path), language=config.language, beam_size=config.beam_size,
        word_timestamps=True, vad_filter=False,
    )
    result = normalize_result(segments, info)
    logger.info("[ASR] Language: %s; Segments: %d; Words: %d", result.language,
                len(result.segments), sum(len(s.words) for s in result.segments))
    return result
