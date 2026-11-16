from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from backend.asr import STTConfig, normalize_result, transcribe_audio


class ASRTests(unittest.TestCase):
    def info(self):
        return SimpleNamespace(language="ko", language_probability=0.99, duration=4.5)

    def segment(self, words):
        return SimpleNamespace(text=" 안녕, 세상! ", start=0.5, end=3.0, words=words)

    def test_normalization_preserves_unicode_punctuation_and_timestamps(self):
        words = [SimpleNamespace(word=" 안녕,", start=0.5, end=1.5, probability=0.8),
                 SimpleNamespace(word=" 세상!", start=2.0, end=2.8, probability=0.9),
                 SimpleNamespace(word=" ", start=3.0, end=3.0)]
        result = normalize_result(iter([self.segment(words)]), self.info())
        self.assertEqual(result.segments[0].text, "안녕, 세상!")
        self.assertEqual(result.segments[0].words[0].text, " 안녕,")
        self.assertEqual(result.segments[0].words[1].start, 2.0)
        self.assertEqual(result.segments[0].words[1].probability, 0.9)
        self.assertEqual(len(result.segments[0].words), 2)
        self.assertEqual(result.duration, 4.5)

    def test_bad_word_timing_is_reported_without_losing_text(self):
        for start, end in [(None, None), (2, 1), (float("nan"), 1)]:
            with self.subTest(start=start, end=end), self.assertLogs("backend.asr", level="WARNING"):
                word = SimpleNamespace(word=" 안녕, 세상!", start=start, end=end)
                result = normalize_result([self.segment([word])], self.info())
                self.assertIsNone(result.segments[0].words[0].start)
                self.assertEqual(result.segments[0].text, "안녕, 세상!")
                self.assertEqual(len(result.warnings), 1)

    def test_missing_word_list_retains_segment(self):
        result = normalize_result([self.segment(None)], self.info())
        self.assertEqual(result.segments[0].words, [])
        self.assertEqual(result.segments[0].text, "안녕, 세상!")

    def test_missing_timestamp_attributes_are_reported(self):
        with self.assertLogs("backend.asr", level="WARNING"):
            result = normalize_result([self.segment([SimpleNamespace(word=" 안녕, 세상!")])], self.info())
        self.assertIsNone(result.segments[0].words[0].start)
        self.assertEqual(len(result.warnings), 1)

    def test_invalid_segment_timing_rejected(self):
        segment = self.segment([])
        segment.end = 0
        with self.assertRaisesRegex(ValueError, "end >= start"):
            normalize_result([segment], self.info())

    def test_model_load_and_transcribe_exactly_once(self):
        fake_model = Mock()
        fake_model.transcribe.return_value = (iter([self.segment([])]), self.info())
        factory = Mock(return_value=fake_model)
        with TemporaryDirectory() as directory:
            audio = Path(directory) / "test.wav"
            audio.touch()
            with patch.dict("sys.modules", {"faster_whisper": SimpleNamespace(WhisperModel=factory)}):
                result = transcribe_audio(audio, STTConfig())
        factory.assert_called_once_with("small", device="cpu", compute_type="int8")
        fake_model.transcribe.assert_called_once()
        options = fake_model.transcribe.call_args.kwargs
        self.assertTrue(options["word_timestamps"])
        self.assertEqual(options["language"], "ko")
        self.assertFalse(options["vad_filter"])
        self.assertEqual(result.language, "ko")

    def test_config_validation(self):
        for options in [{"word_timestamps": False}, {"beam_size": 0}, {"device": "unknown"},
                        {"timing_tolerance_seconds": -1}]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                STTConfig(**options)


if __name__ == "__main__":
    unittest.main()
