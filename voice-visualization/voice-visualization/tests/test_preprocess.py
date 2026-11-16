from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from backend.asr import ASRResult, ASRSegment, ASRWord, STTConfig
from backend.preprocess import build_timeline, preprocess_audio
from backend.schemas import Timeline


def example_result():
    return ASRResult("ko", 0.99, 5, [
        ASRSegment("안녕, 세상!", 0.5, 3, [
            ASRWord(" 안녕,", 0.5, 1.5, 0.9), ASRWord(" 세상!", 2, 2.8, 0.9),
        ])
    ])


class PreprocessTests(unittest.TestCase):
    def build(self, result=None):
        return build_timeline(result or example_result(), "../audio/test.wav", STTConfig(), "test.wav")

    def test_ids_text_neutral_defaults_and_raw_gap(self):
        timeline = self.build()
        segment = timeline.segments[0]
        self.assertEqual(segment.id, "seg_0001")
        self.assertEqual(segment.text, "안녕, 세상!")
        self.assertEqual([w.id for w in segment.words], ["word_0001_0001", "word_0001_0002"])
        self.assertEqual([w.pause_before for w in segment.words], [None, 0.5])
        for word in segment.words:
            self.assertEqual(asdict(word.style), dict(emphasis=False, extension=False, pause_before=False))
            self.assertEqual(asdict(word.visual), dict(color="#FFFFFF", font_weight=500))
            self.assertEqual(word.units, [])
            self.assertEqual(word.timing_source, "word")
        self.assertIsNone(timeline.normalization.pitch)
        self.assertIsNone(timeline.normalization.volume)
        self.assertEqual(asdict(self.build()).get("segments"), asdict(timeline)["segments"])

    def test_tiny_negative_artifact_clamps_to_zero(self):
        result = example_result()
        result.segments[0].words[1].start = 1.5 - 1e-8
        word = self.build(result).segments[0].words[1]
        self.assertEqual(word.start, 1.5)
        self.assertEqual(word.pause_before, 0)

    def test_missing_invalid_or_overlapping_word_timing_uses_reported_fallback(self):
        for start, end in [(None, None), (2, 1), (1.0, 2.8), (2, 4)]:
            result = example_result()
            result.segments[0].words[1].start = start
            result.segments[0].words[1].end = end
            with self.subTest(start=start, end=end), self.assertLogs("backend.preprocess", level="WARNING"):
                timeline = self.build(result)
            self.assertEqual(timeline.segments[0].text, "안녕, 세상!")
            self.assertEqual(timeline.segments[0].words[0].text, timeline.segments[0].text)
            self.assertEqual(timeline.segments[0].words[0].timing_source, "segment_fallback")
            self.assertTrue(timeline.metadata["warnings"])
            Timeline.from_dict(asdict(timeline))

    def test_missing_words_and_mismatched_punctuation_preserve_segment(self):
        for words in [[], [ASRWord("안녕", 0.5, 1.5)]]:
            result = example_result()
            result.segments[0].words = words
            with self.assertLogs("backend.preprocess", level="WARNING"):
                timeline = self.build(result)
            self.assertEqual(timeline.segments[0].words[0].text, "안녕, 세상!")

    def test_unspaced_and_repeated_whitespace_transcript(self):
        for text, expected in [("안녕,세상!", ""), ("안녕,  세상!", "  ")]:
            result = example_result()
            result.segments[0].text = text
            timeline = self.build(result)
            self.assertEqual(timeline.segments[0].words[1].separator, expected)
            self.assertEqual(timeline.segments[0].text, text)
            Timeline.from_dict(asdict(timeline))

    def test_invalid_segment_timing_rejected(self):
        result = example_result()
        result.segments[0].end = 0
        with self.assertRaisesRegex(ValueError, "end >= start"):
            self.build(result)

    def test_duration_is_full_media_not_last_word(self):
        self.assertEqual(self.build().audio.duration, 5)
        result = example_result()
        result.duration = 2
        with self.assertRaisesRegex(ValueError, "duration"):
            self.build(result)

    def test_serialization_single_pass_relative_url_and_metadata(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            audio = root / "audio" / "한글 #1.wav"
            audio.parent.mkdir()
            audio.touch()
            output = root / "processed" / "timeline.json"
            with patch("backend.preprocess.transcribe_audio", return_value=example_result()) as transcribe:
                timeline = preprocess_audio(audio, output, STTConfig(), skip_audio_features=True)
            transcribe.assert_called_once()
            loaded = Timeline.load(output)
            self.assertEqual(asdict(loaded), asdict(timeline))
            self.assertEqual(loaded.audio.src, "../audio/%ED%95%9C%EA%B8%80%20%231.wav")
            self.assertEqual(loaded.metadata["source_audio"], audio.name)
            self.assertEqual(loaded.metadata["stt_model"], "small")
            self.assertNotIn(str(root), output.read_text(encoding="utf-8"))
            self.assertIn("안녕", output.read_text(encoding="utf-8"))

    def test_no_speech_is_explicit_valid_empty_timeline(self):
        with TemporaryDirectory() as directory:
            audio = Path(directory) / "empty.wav"
            audio.touch()
            output = Path(directory) / "timeline.json"
            with patch("backend.preprocess.transcribe_audio", return_value=ASRResult("ko", 0, 3, [])), self.assertLogs("backend.preprocess", level="WARNING"):
                timeline = preprocess_audio(audio, output, skip_audio_features=True)
            self.assertEqual(Timeline.load(output).segments, [])
            self.assertIn("No speech segments found", timeline.metadata["warnings"])

    def test_input_and_output_errors_before_asr(self):
        with TemporaryDirectory() as directory, patch("backend.preprocess.transcribe_audio") as transcribe:
            audio = Path(directory) / "audio.wav"
            with self.assertRaises(FileNotFoundError): preprocess_audio(audio, audio)
            audio.touch()
            with self.assertRaises(ValueError): preprocess_audio(audio, audio)
            transcribe.assert_not_called()

    def test_local_model_metadata_does_not_expose_absolute_path(self):
        with TemporaryDirectory() as directory:
            model = Path(directory) / "local-model"
            timeline = build_timeline(example_result(), "../audio/test.wav",
                                      STTConfig(model=str(model)), "test.wav")
            self.assertEqual(timeline.metadata["stt_model"], "local-model")
            self.assertNotIn(directory, json.dumps(asdict(timeline)))


if __name__ == "__main__":
    unittest.main()
