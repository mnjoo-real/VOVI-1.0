from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import unittest
from unittest.mock import patch

from backend.schemas import AcousticFeatures, Audio, DerivedFeatures, Normalization, Segment, Timeline, Word
from backend.speech_style import (
    SpeechStyleConfig, ThresholdStrategy, apply_speech_styles, derive_duration_proxy,
    detect_emphasis, detect_extension, detect_pause, event_list, korean_syllable_count, resolve_threshold,
)

ROOT = Path(__file__).resolve().parents[1]


def full_fixture():
    words = [
        Word("w1", "중요한", 0, .15, pause_before=0, separator="", acoustic=AcousticFeatures(.1, 100, 1, 10, 10, "voiced")),
        Word("w2", "정말", .35, 1.15, pause_before=.2, separator=" ", acoustic=AcousticFeatures(.5, 200, 1, 10, 10, "voiced")),
        Word("w3", "꼭", 2.15, 3.15, pause_before=1, separator=" ", acoustic=AcousticFeatures(1, 300, 1, 10, 10, "voiced")),
    ]
    return Timeline("0.1", Audio("../audio/speech_full.wav", 4), Normalization(None, None),
                    [Segment("s1", 0, 3.15, "중요한 정말 꼭", words)], {"source_audio": "speech_full.wav"})


class SpeechStyleTests(unittest.TestCase):
    def setUp(self):
        self.config = SpeechStyleConfig.load(ROOT / "config/speech_style.yaml")

    def test_korean_syllable_count(self):
        for text, count in [("중요한", 3), ("정말!", 2), ("2026", 0), ("hello", 0),
                            ("AI 기술 2026", 2), ("", 0), ("…~!?", 0)]:
            with self.subTest(text=text):
                self.assertEqual(korean_syllable_count(text), count)

    def test_proxy_punctuation_missing_and_mixed_pronunciation(self):
        derived = derive_duration_proxy("중요한!", .6)
        self.assertAlmostEqual(derived.duration_per_syllable, .2)
        self.assertTrue(derived.extension_available)
        for text in ["AI기술", "123", "hello", ""]:
            self.assertFalse(derive_duration_proxy(text, .6).extension_available)
            self.assertIsNone(derive_duration_proxy(text, .6).duration_per_syllable)
        self.assertFalse(derive_duration_proxy("정말", 0).extension_available)

    def test_extension_strict_conjunction_without_pitch(self):
        self.assertTrue(detect_extension(.3, .2, .2, .1))
        for duration, rms in [(.2, .2), (.3, .1), (.1, .2), (None, .2), (.3, None)]:
            self.assertFalse(detect_extension(duration, rms, .2, .1))

    def test_emphasis_strict_conjunction_and_missing_f0(self):
        self.assertTrue(detect_emphasis(300, .2, 200, .1))
        for f0, rms in [(300, .1), (200, .2), (None, .2), (0, .2), (float("nan"), .2)]:
            self.assertFalse(detect_emphasis(f0, rms, 200, .1))

    def test_pause_strict_comparison_and_missing_gap(self):
        self.assertTrue(detect_pause(.6, .5))
        for gap in [.5, .4, 0, None, float("nan"), -1]:
            self.assertFalse(detect_pause(gap, .5))

    def test_thresholds_quantile_null_empty_fixed_and_determinism(self):
        strategy = ThresholdStrategy("quantile", quantile=.5)
        self.assertEqual(resolve_threshold([100, None, 150, 200, float("nan")], strategy), 150)
        self.assertEqual(resolve_threshold([100, None, 150, 200], strategy), 150)
        self.assertIsNone(resolve_threshold([None], strategy))
        self.assertEqual(resolve_threshold([1, 2], ThresholdStrategy("fixed", value=5)), 5)
        for q in [-.1, 1.1, None, float("nan"), True]:
            with self.subTest(q=q), self.assertRaises(ValueError):
                ThresholdStrategy("quantile", quantile=q)

    def test_multiple_labels_preserve_raw_features_and_text(self):
        timeline = full_fixture()
        before = deepcopy(asdict(timeline))
        with patch("backend.ahn_mapping.pitch_to_color", side_effect=AssertionError("mapping forbidden")), \
             patch("backend.ahn_mapping.volume_to_font_weight", side_effect=AssertionError("mapping forbidden")):
            analysis = apply_speech_styles(timeline, self.config)
        last = timeline.segments[0].words[-1]
        self.assertTrue(all(asdict(last.style).values()))
        self.assertFalse(timeline.metadata["visual_mapping_enabled"])
        self.assertEqual(analysis["counts"]["extension"]["count"], 1)
        self.assertAlmostEqual(analysis["counts"]["extension"]["percentage"], 100 / 3)
        for old, word in zip(before["segments"][0]["words"], timeline.segments[0].words):
            for key in ["text", "start", "end", "duration", "pause_before", "acoustic", "visual"]:
                self.assertEqual(old[key], asdict(word)[key])
        self.assertEqual(timeline.segments[0].text, before["segments"][0]["text"])
        self.assertEqual(asdict(timeline.normalization), before["normalization"])
        self.assertEqual(len(event_list(timeline)), 1)
        self.assertEqual(asdict(Timeline.from_dict(asdict(timeline))), asdict(timeline))

    def test_full_authority_and_empty_populations(self):
        timeline = full_fixture()
        timeline.metadata["source_audio"] = "speech_debug.wav"
        with self.assertRaisesRegex(ValueError, "authoritative"):
            apply_speech_styles(timeline, self.config)
        timeline = full_fixture()
        for word in timeline.segments[0].words:
            word.acoustic = AcousticFeatures(rms=.1, status="unvoiced")
            word.pause_before = None
        with self.assertLogs("backend.speech_style", level="WARNING"):
            analysis = apply_speech_styles(timeline, self.config)
        self.assertIsNone(analysis["thresholds"]["emphasis_pitch_hz"])
        self.assertIsNone(analysis["thresholds"]["pause_gap_seconds"])
        self.assertTrue(all(not w.style.emphasis and not w.style.pause_before for w in timeline.segments[0].words))

    def test_missing_gap_is_not_fabricated_as_zero(self):
        timeline = full_fixture()
        data = asdict(timeline)
        del data["segments"][0]["words"][1]["pause_before"]
        loaded = Timeline.from_dict(data)
        self.assertIsNone(loaded.segments[0].words[1].pause_before)

    def test_inconsistent_derived_duration_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duration-per-syllable"):
            Word("w", "정말", 0, 1, derived=DerivedFeatures(2, .1, True))


if __name__ == "__main__":
    unittest.main()
