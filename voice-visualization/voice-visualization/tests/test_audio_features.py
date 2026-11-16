from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

import numpy as np

from backend.asr import ASRResult, ASRSegment, ASRWord, STTConfig
from backend.audio_features import (
    AudioData, AudioFeatureConfig, descriptive_statistics, enrich_timeline,
    extract_duration, extract_interval_features, extract_pitch, extract_rms,
    load_audio, recording_statistics, slice_audio, summarize_pitch,
)
from backend.preprocess import build_timeline, preprocess_audio
from backend.schemas import AcousticFeatures, Timeline, Unit, Word


CONFIG = AudioFeatureConfig()
SR = CONFIG.sample_rate


def sine(frequency, duration=1.0, amplitude=1.0):
    return (amplitude * np.sin(2 * np.pi * frequency * np.arange(round(SR * duration)) / SR)).astype(np.float32)


class AudioFeatureTests(unittest.TestCase):
    def test_rms_silence_constant_sine_and_empty(self):
        self.assertEqual(extract_rms(np.zeros(SR, dtype=np.float32)), 0)
        self.assertAlmostEqual(extract_rms(np.full(SR, .25, dtype=np.float32)), .25)
        self.assertAlmostEqual(extract_rms(sine(220)), 1 / np.sqrt(2), places=6)
        self.assertIsNone(extract_rms(np.empty(0, dtype=np.float32)))
        with self.assertRaisesRegex(ValueError, "floating-point"):
            extract_rms(np.ones(10, dtype=np.int16))

    def test_pitch_220_and_440(self):
        for frequency in (220, 440):
            with self.subTest(frequency=frequency):
                result = extract_pitch(sine(frequency), SR, CONFIG)
                print(f"Synthetic {frequency} Hz: median F0={result.f0_hz:.3f} Hz, voiced fraction={result.voiced_fraction:.3f}")
                self.assertAlmostEqual(result.f0_hz, frequency, delta=frequency * .03)
                self.assertGreater(result.voiced_fraction, .9)

    def test_silence_noise_and_short_pitch(self):
        silence = extract_pitch(np.zeros(SR, dtype=np.float32), SR, CONFIG)
        self.assertIsNone(silence.f0_hz)
        self.assertEqual(silence.voiced_fraction, 0)
        short = extract_interval_features(sine(220, .01), SR, 0, .01, CONFIG)
        self.assertIsNotNone(short.rms)
        self.assertIsNone(short.f0_hz)
        self.assertEqual(short.status, "too_short")
        noise = np.random.default_rng(1).normal(0, .1, SR).astype(np.float32)
        result = extract_pitch(noise, SR, CONFIG)
        self.assertIsNone(result.f0_hz)

    def test_low_amplitude_voiced_signal_is_measured(self):
        features = extract_interval_features(sine(220, amplitude=.0001), SR, 0, 1, CONFIG)
        self.assertGreater(features.rms, 0)
        self.assertAlmostEqual(features.f0_hz, 220, delta=7)

    def test_duration_and_slicing(self):
        signal = np.arange(100, dtype=np.float32)
        self.assertAlmostEqual(extract_duration(.1, .35), .25)
        self.assertEqual(extract_duration(.2, .2), 0)
        np.testing.assert_array_equal(slice_audio(signal, 100, .1, .35), signal[10:35])
        np.testing.assert_array_equal(slice_audio(signal, 100, -.01, 1.00001), signal)
        for start, end in [(1, 0), (.2, .2), (2, 3), (float("nan"), 1)]:
            with self.subTest(start=start), self.assertRaises(ValueError):
                slice_audio(signal, 100, start, end)
            self.assertEqual(extract_interval_features(signal, 100, start, end).status, "invalid_interval")
        with self.assertRaises(ValueError):
            extract_duration(1, 0)

    def test_pitch_bounds_and_unvoiced_are_excluded_without_clamping(self):
        result = summarize_pitch([100, 0, np.nan, 150, 5000, 200],
                                 [True] * 6, [1] * 6, [1] * 6, CONFIG)
        self.assertEqual(result.f0_hz, 150)
        self.assertEqual(result.voiced_frame_count, 3)
        self.assertEqual(result.voiced_fraction, .5)
        result = summarize_pitch([5000], [True], [1], [1], CONFIG)
        self.assertIsNone(result.f0_hz)

    def test_statistics_and_empty_pitch(self):
        stats = descriptive_statistics([100, None, 150, 200])
        self.assertEqual(asdict(stats), dict(min=100, median=150, max=200, valid_count=3))
        self.assertEqual(asdict(descriptive_statistics([None])), dict(min=None, median=None, max=None, valid_count=0))
        word = Word("w", "text", 0, 1, acoustic=AcousticFeatures(rms=0, status="unvoiced"))
        summary = recording_statistics([word], CONFIG)
        self.assertEqual(summary.pitch.valid_count, 0)
        self.assertEqual(summary.volume.min, 0)
        self.assertEqual(summary.duration.median, 1)

    def test_audio_loading_stereo_mean_and_resample(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "stereo.wav"
            # PCM channels 0.5 and 0.0 downmix to 0.25; verify integer-to-float conversion.
            pcm = np.tile([16384, 0], (8000, 1)).astype("<i2")
            with wave.open(str(path), "wb") as stream:
                stream.setparams((2, 2, 8000, 0, "NONE", "not compressed"))
                stream.writeframes(pcm.tobytes())
            audio = load_audio(path, SR)
        self.assertEqual(audio.source_channels, 2)
        self.assertEqual(audio.source_sample_rate, 8000)
        self.assertEqual(audio.sample_rate, SR)
        self.assertEqual(len(audio.waveform), SR)
        self.assertAlmostEqual(extract_rms(audio.waveform[100:-100]), .25, places=5)

    def test_schema_duration_acoustic_and_future_unit(self):
        acoustic = AcousticFeatures(.1, 220, 1, 10, 10, "voiced")
        unit = Unit("x", 0, .1, acoustic=acoustic)
        self.assertEqual(unit.duration, .1)
        with self.assertRaisesRegex(ValueError, "Duration"):
            Word("w", "text", 0, 1, duration=2)
        for kwargs in [{"rms": -1}, {"f0_hz": 0}, {"rms": float("nan")}, {"voiced_fraction": 2}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                AcousticFeatures(**kwargs)

    def test_configuration_rejects_invalid_parameters(self):
        for kwargs in [{"fmin_hz": 0}, {"fmax_hz": 9000}, {"frame_size": 32},
                       {"pitch_backend": "unknown"}, {"hop_size": 0}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                AudioFeatureConfig(**kwargs)

    def test_enrichment_skips_bad_interval_and_preserves_canonical_data(self):
        result = ASRResult("ko", 1, 1, [ASRSegment("one two", 0, 1, [
            ASRWord("one", 0, .5), ASRWord("two", .5, 1)])])
        timeline = build_timeline(result, "audio.wav", STTConfig(), "audio.wav")
        timeline.segments[0].words[0].start = timeline.segments[0].words[0].end = .5
        with self.assertLogs("backend.audio_features", level="WARNING") as log:
            enrich_timeline(timeline, AudioData(sine(220), SR, SR, 1), CONFIG)
        self.assertTrue(any("word_0001_0001" in message for message in log.output))
        self.assertEqual(timeline.segments[0].words[0].acoustic.status, "invalid_interval")
        self.assertIsNotNone(timeline.segments[0].words[1].acoustic.f0_hz)
        self.assertEqual(timeline.segments[0].text, "one two")

    def test_complete_preprocess_mocked_asr_loads_once_and_roundtrips(self):
        result = ASRResult("ko", 1, 1, [ASRSegment("one two", 0, 1, [
            ASRWord("one", 0, .4), ASRWord("two", .6, 1)])])
        audio = AudioData(sine(220), SR, SR, 1)
        with TemporaryDirectory() as directory:
            source = Path(directory) / "audio.wav"
            source.touch()
            output = Path(directory) / "timeline.json"
            with patch("backend.preprocess.transcribe_audio", return_value=result) as asr, \
                 patch("backend.audio_features.load_audio", return_value=audio) as load:
                timeline = preprocess_audio(source, output, STTConfig(), feature_config=CONFIG)
            asr.assert_called_once()
            load.assert_called_once()
            loaded = Timeline.load(output)
            self.assertEqual(asdict(timeline), asdict(loaded))
            self.assertEqual(loaded.normalization.pitch.valid_count, 2)
            self.assertAlmostEqual(loaded.segments[0].words[1].pause_before, .2)
            self.assertNotIn("NaN", output.read_text())
            for word in loaded.segments[0].words:
                self.assertEqual(asdict(word.style), dict(emphasis=False, extension=False, pause_before=False))
                self.assertEqual(asdict(word.visual), dict(color="#FFFFFF", font_weight=500))

    def test_boundary_clipping_warns_and_keeps_canonical_duration(self):
        result = ASRResult("ko", 1, 1.01, [ASRSegment("one", 0, 1.01, [ASRWord("one", 0, 1.01)])])
        timeline = build_timeline(result, "audio.wav", STTConfig(), "audio.wav")
        with self.assertLogs("backend.audio_features", level="WARNING") as log:
            enrich_timeline(timeline, AudioData(np.zeros(SR, dtype=np.float32), SR, SR, 1), CONFIG)
        self.assertTrue(any("word_0001_0001" in message and "clipped" in message for message in log.output))
        word = timeline.segments[0].words[0]
        self.assertEqual(word.duration, 1.01)
        self.assertEqual(word.acoustic.rms, 0)
        self.assertIsNone(word.acoustic.f0_hz)
        Timeline.from_dict(asdict(timeline))

    def test_pitch_failure_keeps_rms_and_reports_word_id(self):
        result = ASRResult("ko", 1, 1, [ASRSegment("one", 0, 1, [ASRWord("one", 0, 1)])])
        timeline = build_timeline(result, "audio.wav", STTConfig(), "audio.wav")
        with patch("backend.audio_features.extract_pitch", side_effect=ValueError("bad estimate")), \
             self.assertLogs("backend.audio_features", level="WARNING") as log:
            enrich_timeline(timeline, AudioData(sine(220), SR, SR, 1), CONFIG)
        self.assertEqual(timeline.segments[0].words[0].acoustic.status, "pitch_error")
        self.assertIsNotNone(timeline.segments[0].words[0].acoustic.rms)
        self.assertIsNone(timeline.segments[0].words[0].acoustic.f0_hz)
        self.assertTrue(any("word_0001_0001" in message for message in log.output))


if __name__ == "__main__":
    unittest.main()
