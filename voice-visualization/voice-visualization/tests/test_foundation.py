from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np

from backend.audio_features import AudioFeatureConfig
from backend.continuous_pitch import PitchTrack, aggregate_pitch, extract_continuous_pitch
from backend.timing import global_gaps, apply_global_gaps
from backend.asr import ASRResult, ASRSegment, ASRWord, STTConfig
from backend.preprocess import build_timeline
from backend.schemas import AcousticFeatures, Timeline, Word
from backend.speech_style import detect_word_styles
from backend.debug_clip import derive_debug_timeline
from backend.foundation_validation import correct_timing, compare_pitch, rms_audit

ROOT = Path(__file__).resolve().parents[1]


class GlobalTimingTests(unittest.TestCase):
    def test_same_cross_segment_zero_positive_and_first(self):
        rows = [dict(id="a", start=0, end=1, segment_id="s1"), dict(id="b",start=1.8,end=2.2,segment_id="s2"),dict(id="c",start=2.2,end=3,segment_id="s2")]
        result = global_gaps(list(reversed(rows)))
        self.assertIsNone(result["a"]["gap_before"])
        self.assertAlmostEqual(result["b"]["gap_before"], .8)
        self.assertTrue(result["b"]["segment_boundary"])
        self.assertEqual(result["c"]["gap_before"], 0)
        self.assertFalse(result["c"]["segment_boundary"])

    def test_tiny_and_meaningful_overlap(self):
        for delta, expected in [(1e-8,None),(1e-6,None),(.15,.15)]:
            rows = [dict(id="a",start=0,end=1,segment_id="s"),dict(id="b",start=1-delta,end=2,segment_id="s")]
            result = global_gaps(rows)["b"]
            self.assertEqual(result["gap_before"],0)
            if expected is None: self.assertIsNone(result["overlap_before"])
            else: self.assertAlmostEqual(result["overlap_before"],expected)

    def test_missing_fallback_and_tie_order(self):
        rows = [dict(id="missing",start=None,end=None,segment_id="s0"),dict(id="b",start=0,end=1,segment_id="s"),
                dict(id="a",start=0,end=1,segment_id="s",timing_source="segment_fallback"),dict(id="c",start=1.5,end=2,segment_id="s2")]
        result = global_gaps(rows)
        self.assertFalse(result["missing"]["timing_available"])
        self.assertIsNone(result["a"]["previous_id"])
        self.assertEqual(result["b"]["previous_id"],"a")
        self.assertEqual(result["c"]["gap_before"],.5)

    def test_build_and_pause_cross_segment_regression(self):
        result = ASRResult("ko",1,3,[ASRSegment("A",0,1,[ASRWord("A",0,1)]),ASRSegment("B",1.8,2.2,[ASRWord("B",1.8,2.2)])])
        timeline = build_timeline(result,"x",STTConfig(),"speech_full.wav")
        word = timeline.segments[1].words[0]
        self.assertAlmostEqual(word.pause_before,.8)
        word.acoustic = AcousticFeatures(rms=.1,status="unvoiced")
        thresholds = dict(extension_duration_per_syllable=1,extension_min_rms=1,emphasis_pitch_hz=500,emphasis_rms=1,pause_gap_seconds=.46)
        self.assertTrue(detect_word_styles(word, thresholds).pause_before)
        word.timing_source = "segment_fallback"
        self.assertFalse(detect_word_styles(word, thresholds).pause_before)

    def test_debug_rebase_and_production_immutability(self):
        full = json.loads((ROOT/"data/processed/speech_full_timeline.json").read_text(encoding="utf-8"))
        before = deepcopy(full)
        corrected, report = correct_timing(full)
        self.assertEqual(full,before)
        self.assertEqual(corrected["metadata"]["speech_style_analysis"]["thresholds"],full["metadata"]["speech_style_analysis"]["thresholds"])
        for original, updated in zip([w for s in full["segments"] for w in s["words"]],[w for s in corrected["segments"] for w in s["words"]]):
            for field in ("id","text","start","end","duration","separator","acoustic","derived","units"):
                self.assertEqual(original.get(field),updated.get(field))
            for field in ("color","font_weight","emphasis_marker","extension_marker"):
                self.assertEqual(original["visual"][field],updated["visual"][field])
            for field in ("emphasis","extension"):
                self.assertEqual(original["style"][field],updated["style"][field])
        model = Timeline.from_dict(corrected)
        debug = derive_debug_timeline(model,590.02,635.08,"x")
        lookup = {w.id:w for s in model.segments for w in s.words}
        for s in debug.segments:
            for w in s.words:
                source = lookup[w.id]
                self.assertEqual(w.pause_before,source.pause_before)
                self.assertEqual(w.acoustic,source.acoustic)
                self.assertEqual(w.style,source.style)
                self.assertEqual(w.visual,source.visual)
                self.assertAlmostEqual(w.start+590.02,source.start)


class ContinuousPitchTests(unittest.TestCase):
    def tone(self,frequency,seconds=1):
        return (.1*np.sin(2*np.pi*frequency*np.arange(int(16000*seconds))/16000)).astype(np.float32)

    def test_220_hz(self):
        track = extract_continuous_pitch(self.tone(220),16000)
        result = aggregate_pitch(track,.2,.8)
        self.assertAlmostEqual(result.f0_hz,220,delta=4.4)
        self.assertAlmostEqual(track.timestamps[0],.032)
        self.assertAlmostEqual(track.timestamps[1] - track.timestamps[0],.01)

    def test_440_hz(self):
        result = aggregate_pitch(extract_continuous_pitch(self.tone(440),16000),.2,.8)
        self.assertAlmostEqual(result.f0_hz,440,delta=8.8)

    def test_silence(self):
        track = extract_continuous_pitch(np.zeros(16000,dtype=np.float32),16000)
        self.assertFalse(track.voiced.any())
        self.assertIsNone(aggregate_pitch(track,0,1).f0_hz)

    def test_tone_silence_tone_and_determinism(self):
        signal = np.concatenate((self.tone(220),np.zeros(16000,dtype=np.float32),self.tone(440)))
        a = extract_continuous_pitch(signal,16000); b = extract_continuous_pitch(signal,16000)
        np.testing.assert_array_equal(a.timestamps,b.timestamps)
        np.testing.assert_array_equal(a.voiced,b.voiced)
        np.testing.assert_allclose(a.f0_hz,b.f0_hz,equal_nan=True)
        for start,end,expected in [(.2,.8,220),(1.2,1.8,None),(2.2,2.8,440)]:
            first = aggregate_pitch(a,start,end); second = aggregate_pitch(b,start,end)
            self.assertEqual(first,second)
            if expected is None: self.assertIsNone(first.f0_hz)
            else: self.assertAlmostEqual(first.f0_hz,expected,delta=expected*.02)

    def test_exact_half_open_edges_and_unvoiced_exclusion(self):
        track = PitchTrack(np.array([.9,1,1.2,1.5,2]),np.array([100,220,0,440,900]),np.ones(5),np.array([True,True,False,True,True]),np.ones(5),{})
        result = aggregate_pitch(track,1,2)
        self.assertEqual(result.f0_hz,330)
        self.assertEqual((result.frame_count,result.voiced_frame_count),(3,2))
        self.assertIsNone(aggregate_pitch(track,1.1,1.3).f0_hz)
        self.assertIsNone(aggregate_pitch(track,3,4).f0_hz)
        self.assertEqual(aggregate_pitch(track,2,2).status,"invalid_interval")
        with TemporaryDirectory() as directory:
            path = Path(directory)/"track.npz"; track.save(path); loaded = PitchTrack.load(path)
            self.assertEqual(aggregate_pitch(loaded,1,2),result)

    def test_one_tracker_call_and_mode_validation(self):
        import librosa
        with patch("librosa.pyin",wraps=librosa.pyin) as estimator:
            track = extract_continuous_pitch(self.tone(220),16000)
            for start,end in [(0,.3),(.3,.5),(.5,1)]: aggregate_pitch(track,start,end)
        self.assertEqual(estimator.call_count,1)
        with self.assertRaises(ValueError): AudioFeatureConfig(mode="other")

    def test_continuous_configuration_runs_once_and_preserves_rms(self):
        from backend.audio_features import AudioData, enrich_timeline
        source = ASRResult("ko",1,1,[ASRSegment("A B",0,1,[ASRWord("A",0,.03),ASRWord("B",.1,1)])])
        timeline = build_timeline(source,"x",STTConfig(),"speech_full.wav")
        audio = AudioData(self.tone(220),16000,16000,1)
        import librosa
        with patch("librosa.pyin",wraps=librosa.pyin) as estimator:
            enrich_timeline(timeline,audio,replace(AudioFeatureConfig(),mode="continuous"))
        self.assertEqual(estimator.call_count,1)
        self.assertEqual(timeline.metadata["audio_features"]["mode"],"continuous")
        self.assertAlmostEqual(timeline.segments[0].words[1].acoustic.f0_hz,220,delta=4.4)
        self.assertGreater(timeline.segments[0].words[0].acoustic.rms,0)
        Timeline.from_dict(asdict(timeline))

if __name__ == "__main__": unittest.main()
