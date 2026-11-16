from copy import deepcopy
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

import numpy as np
import soundfile as sf

from backend.debug_clip import DebugClipConfig, choose_debug_window, derive_debug_timeline, make_debug_clip, write_audio_excerpt
from backend.schemas import AcousticFeatures, Audio, Normalization, Segment, Timeline, Word
from backend.speech_style import SpeechStyleConfig, apply_speech_styles

ROOT = Path(__file__).resolve().parents[1]


def long_fixture():
    segments = []
    for index in range(100):
        start = index * 2.0
        acoustic = AcousticFeatures(.1 + (index % 5) * .05, 150 + index % 7 * 20, 1, 10, 10, "voiced")
        word = Word(f"w{index}", "안녕", start, start + .5 + index % 3 * .1,
                    pause_before=index % 4 * .1, separator="", acoustic=acoustic)
        segments.append(Segment(f"s{index}", start, word.end, word.text, [word]))
    return Timeline("0.1", Audio("../audio/speech_full.wav", 200), Normalization(None, None),
                    segments, {"source_audio": "speech_full.wav"})


class DebugClipTests(unittest.TestCase):
    def setUp(self):
        self.config = DebugClipConfig.load(ROOT / "config/debug_clip.yaml")
        self.full = long_fixture()
        apply_speech_styles(self.full, SpeechStyleConfig.load(ROOT / "config/speech_style.yaml"))

    def test_selection_deterministic_avoids_edges_and_word_cuts(self):
        selected = choose_debug_window(self.full, self.config)
        self.assertEqual(selected, choose_debug_window(self.full, self.config))
        self.assertGreaterEqual(selected["source_start"], 30)
        self.assertLessEqual(selected["source_end"], 170)
        self.assertAlmostEqual(selected["duration"], 45, delta=2.5)
        self.assertGreater(selected["candidate_count"], 1)
        for segment in self.full.segments:
            for word in segment.words:
                self.assertFalse(word.start < selected["source_start"] < word.end)
                self.assertFalse(word.start < selected["source_end"] < word.end)
        self.assertNotIn("maximum_rms", selected["raw_components"])

    def test_full_debug_thresholds_and_raw_features_match_without_recalibration(self):
        before = deepcopy(asdict(self.full))
        with patch("backend.speech_style.resolve_threshold", side_effect=AssertionError("debug must not calibrate")):
            debug = derive_debug_timeline(self.full, 40, 85, "../audio/speech_debug.wav")
        self.assertEqual(debug.metadata["speech_style_analysis"], self.full.metadata["speech_style_analysis"])
        self.assertEqual(asdict(debug.normalization), asdict(self.full.normalization))
        self.assertEqual(debug.audio.duration, 45)
        self.assertEqual(debug.segments[0].words[0].start, 0)
        original = {word.id: word for segment in self.full.segments for word in segment.words}
        for segment in debug.segments:
            for word in segment.words:
                source = original[word.id]
                self.assertEqual(word.start, source.start - 40)
                self.assertEqual(word.end, source.end - 40)
                self.assertEqual(asdict(word.acoustic), asdict(source.acoustic))
                self.assertEqual(asdict(word.style), asdict(source.style))
                self.assertEqual(word.pause_before, source.pause_before)
        self.assertEqual(asdict(self.full), before)
        self.assertEqual(asdict(Timeline.from_dict(asdict(debug))), asdict(debug))

    def test_partial_boundary_words_are_explicitly_omitted(self):
        debug = derive_debug_timeline(self.full, .1, 10.1, "debug.wav")
        self.assertIn("w0", debug.metadata["debug_clip"]["partial_words_omitted"])
        self.assertIn("w5", debug.metadata["debug_clip"]["partial_words_omitted"])
        self.assertTrue(all(word.id not in ("w0", "w5") for segment in debug.segments for word in segment.words))

    def test_short_recording_and_invalid_duration(self):
        short = deepcopy(self.full)
        short.segments = short.segments[:5]
        short.audio.duration = 10
        selected = choose_debug_window(short, self.config)
        self.assertEqual(selected["duration"], 10)
        self.assertFalse(selected["intro_outro_avoidance_used"])
        for duration in [20, 70, float("nan")]:
            with self.subTest(duration=duration), self.assertRaises(ValueError):
                replace(self.config, duration=duration)

    def test_stereo_native_rate_samples_preserved_in_valid_wav(self):
        with TemporaryDirectory() as directory:
            source, output = Path(directory) / "source.wav", Path(directory) / "debug.wav"
            rate = 8000
            pcm = np.column_stack((np.arange(rate) % 2000, -(np.arange(rate) % 1000))).astype("<i2")
            with wave.open(str(source), "wb") as stream:
                stream.setparams((2, 2, rate, 0, "NONE", "not compressed"))
                stream.writeframes(pcm.tobytes())
            metadata = write_audio_excerpt(source, output, .2, .8)
            samples, sample_rate = sf.read(output, dtype="float32", always_2d=True)
            self.assertEqual(sample_rate, rate)
            self.assertEqual(samples.shape, (4800, 2))
            np.testing.assert_array_equal(samples, pcm[1600:6400].astype(np.float32) / 32768)
            self.assertEqual(metadata["channels"], 2)
            self.assertEqual(metadata["duration"], .6)

    def test_generator_artifacts_do_not_mutate_full_analysis(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "audio/speech_full.wav"
            source.parent.mkdir()
            with wave.open(str(source), "wb") as stream:
                stream.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
                stream.writeframes(np.zeros(200 * 8000, dtype="<i2").tobytes())
            timeline = root / "processed/speech_full_timeline.json"
            timeline.parent.mkdir()
            timeline.write_text(json.dumps(asdict(self.full), ensure_ascii=False), encoding="utf-8")
            before = hashlib.sha256(timeline.read_bytes()).hexdigest()
            metadata = make_debug_clip(timeline, source, root / "audio/speech_debug.wav",
                                       root / "processed/speech_debug_timeline.json", self.config)
            self.assertEqual(hashlib.sha256(timeline.read_bytes()).hexdigest(), before)
            self.assertTrue((root / "processed/speech_debug_metadata.json").exists())
            debug = Timeline.load(root / "processed/speech_debug_timeline.json")
            self.assertEqual(metadata["resolved_thresholds"], self.full.metadata["speech_style_analysis"]["thresholds"])
            self.assertEqual(debug.metadata["speech_style_analysis"]["thresholds"], metadata["resolved_thresholds"])
            self.assertEqual(metadata["partial_words_omitted"], [])

    def test_debug_outputs_cannot_overwrite_either_authoritative_input(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, timeline = root / "speech_full.wav", root / "speech_full_timeline.json"
            for audio_output, timeline_output, metadata_output in [
                (timeline, root / "debug.json", root / "metadata.json"),
                (root / "debug.wav", source, root / "metadata.json"),
                (root / "debug.wav", root / "debug.json", timeline),
            ]:
                with self.assertRaisesRegex(ValueError, "overwrite"):
                    make_debug_clip(timeline, source, audio_output, timeline_output, self.config, metadata_output)


if __name__ == "__main__":
    unittest.main()
