from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from backend.ahn_mapping import (MappingConfig, apply_visual_mapping, map_visual,
                                pitch_to_color, style_to_markers, volume_to_font_weight)
from backend.debug_clip import derive_debug_timeline
from backend.schemas import (AcousticFeatures, Audio, Normalization, PitchRange,
                             Segment, Style, Timeline, Unit, VolumeRange, Word)
from backend.speech_style import SpeechStyleConfig, apply_speech_styles

ROOT = Path(__file__).resolve().parents[1]


def fixture():
    words = [Word("a", "정말!", 1, 1.8, pause_before=0, separator="",
                  acoustic=AcousticFeatures(.1, 100, 1, 10, 10, "voiced")),
             Word("b", "중요한", 2, 2.8, pause_before=.2, separator=" ",
                  acoustic=AcousticFeatures(.9, 300, 1, 10, 10, "voiced")),
             Word("c", "네", 3, 3.5, pause_before=.2, separator=" ",
                  acoustic=AcousticFeatures(.5, None, 0, 10, 0, "unvoiced"))]
    t = Timeline("0.1", Audio("../audio/speech_full.wav", 5),
                 Normalization(PitchRange(100, 200, 300, 2), VolumeRange(.1, .9, .5, 3)),
                 [Segment("s", 1, 4, "정말! 중요한 네", words)], {"source_audio": "speech_full.wav"})
    apply_speech_styles(t, SpeechStyleConfig.load(ROOT / "config/speech_style.yaml"))
    for w in words:
        w.style = Style()
    words[1].style = Style(emphasis=True, extension=True, pause_before=True)
    return t


def analysis_projection(t):
    data = deepcopy(asdict(t))
    for s in data["segments"]:
        for w in s["words"]:
            w.pop("visual")
            for u in w["units"]:
                u.pop("visual")
    data["metadata"].pop("visual_mapping", None)
    data["metadata"].pop("visual_mapping_enabled", None)
    return data


class VisualMappingTests(unittest.TestCase):
    def test_missing_pitch_and_normalization_are_neutral(self):
        for values in [(None, 100, 200, 300), (200, None, None, None)]:
            self.assertEqual(pitch_to_color(*values), "#FFFFFF")

    def test_continuous_interpolation_and_clamping(self):
        self.assertEqual(pitch_to_color(150, 100, 200, 300), "#C1DFCC")
        self.assertEqual(pitch_to_color(250, 100, 200, 300), "#E9AA9A")
        colors = {pitch_to_color(p, 100, 200, 300) for p in range(100, 301)}
        self.assertGreater(len(colors), 100)
        self.assertEqual(pitch_to_color(99, 100, 200, 300), "#83BF9A")
        self.assertEqual(pitch_to_color(301, 100, 200, 300), "#D35634")

    def test_weight_bin_boundaries_monotonicity_missing_and_collapsed(self):
        for value, weight in [(0, 300), (.249, 300), (.25, 500), (.5, 700), (.75, 900), (1, 900)]:
            self.assertEqual(volume_to_font_weight(value, 0, 1), weight)
        values = [volume_to_font_weight(i / 100, 0, 1) for i in range(-10, 111)]
        self.assertEqual(values, sorted(values))
        self.assertEqual(set(values), {300, 500, 700, 900})
        self.assertEqual(volume_to_font_weight(None, 0, 1), 500)
        self.assertEqual(volume_to_font_weight(.5, None, None), 500)
        self.assertEqual(volume_to_font_weight(.5, .5, .5), 500)

    def test_markers_all_false_and_combined_order(self):
        self.assertEqual(style_to_markers(Style()), dict(extension_marker=None, emphasis_marker=None, pause_before_marker=None))
        markers = style_to_markers(Style(True, True, True))
        config = MappingConfig.load(ROOT / "config/ahn.yaml")
        self.assertEqual("".join(markers[k + "_marker"] for k in config.suffix_order), "~!")
        self.assertEqual(markers["pause_before_marker"], "…")

    def test_mapping_is_independent_from_emphasis(self):
        t = fixture()
        a = t.segments[0].words[1].acoustic
        plain = map_visual(a, Style(), t.normalization)
        emphasis = map_visual(a, Style(emphasis=True), t.normalization)
        self.assertEqual(plain.color, emphasis.color)
        self.assertEqual(plain.font_weight, emphasis.font_weight)
        self.assertEqual(plain.color, "#D35634")
        self.assertIsNone(plain.emphasis_marker)
        self.assertEqual(emphasis.emphasis_marker, "!")

    def test_transcript_raw_semantics_and_statistics_are_immutable(self):
        t = fixture(); before = analysis_projection(t)
        with patch("backend.preprocess.transcribe_audio", side_effect=AssertionError("mapping cannot transcribe")), patch("backend.audio_features.extract_pitch", side_effect=AssertionError("mapping cannot measure")), patch("backend.speech_style.detect_emphasis", side_effect=AssertionError("mapping cannot detect")):
            report = apply_visual_mapping(t)
        self.assertEqual(analysis_projection(t), before)
        self.assertEqual(t.segments[0].words[0].text, "정말!")
        self.assertEqual(report["cue_counts"], dict(extension=1, emphasis=1, pause_before=1))
        self.assertEqual(report["words_with_multiple_cues"], 1)
        self.assertEqual(sum(report["font_weight_counts"].values()), 3)
        self.assertEqual(asdict(Timeline.from_dict(asdict(t))), asdict(t))

    def test_debug_context_required_and_self_normalization_rejected(self):
        full = fixture(); debug = derive_debug_timeline(full, 1, 4, "../audio/speech_debug.wav")
        with self.assertRaises(ValueError): apply_visual_mapping(debug)
        debug.normalization.pitch = PitchRange(100, 150, 300, 2)
        with self.assertRaises(ValueError): apply_visual_mapping(debug, full_context=full)

    def test_full_debug_consistency_and_subsetting_mapped_full(self):
        full = fixture(); debug = derive_debug_timeline(full, 1, 4, "../audio/speech_debug.wav")
        apply_visual_mapping(full); apply_visual_mapping(debug, full_context=full)
        self.assertEqual(full.metadata["visual_mapping"], debug.metadata["visual_mapping"])
        self.assertEqual([w.visual for w in full.segments[0].words], [w.visual for w in debug.segments[0].words])
        subset = derive_debug_timeline(full, 1, 4, "../audio/speech_debug.wav")
        self.assertTrue(subset.metadata["visual_mapping_enabled"])
        self.assertEqual(subset.segments[0].words[1].visual, full.segments[0].words[1].visual)

    def test_unavailable_acoustics_are_neutral(self):
        t = fixture()
        for a in [None, AcousticFeatures(status="invalid_interval"), AcousticFeatures(status="segment_fallback")]:
            v = map_visual(a, Style(), t.normalization)
            self.assertEqual((v.color, v.font_weight), ("#FFFFFF", 500))
        v = map_visual(t.segments[0].words[2].acoustic, Style(), t.normalization)
        self.assertEqual(v.color, "#FFFFFF")
        self.assertEqual(v.font_weight, 700)

    def test_future_unit_measurements_use_same_context(self):
        t = fixture(); w = t.segments[0].words[1]
        w.units = [Unit("중", 2, 2.2, acoustic=AcousticFeatures(.1, 100, 1, 10, 10, "voiced")),
                   Unit("요한", 2.2, 2.8, acoustic=AcousticFeatures(.9, 300, 1, 10, 10, "voiced"))]
        apply_visual_mapping(t)
        self.assertEqual([(u.visual.color, u.visual.font_weight) for u in w.units], [("#83BF9A", 300), ("#D35634", 900)])
        Timeline.from_dict(asdict(t))

    def test_configuration_validated_and_used(self):
        config = MappingConfig.load(ROOT / "config/ahn.yaml")
        with self.assertRaises(ValueError): replace(config, suffix_order=("emphasis", "emphasis"))
        with self.assertRaises(ValueError): replace(config, font_weights=(300, 500, 900))
        changed = replace(config, high_color="#112233", punctuation={**config.punctuation, "emphasis": "‼"})
        self.assertEqual(pitch_to_color(300, 100, 200, 300, config=changed), "#112233")
        self.assertEqual(style_to_markers(Style(emphasis=True), config=changed)["emphasis_marker"], "‼")

    def test_cli_maps_cached_full_and_debug_and_writes_reports(self):
        full = fixture(); debug = derive_debug_timeline(full, 1, 4, "../audio/speech_debug.wav")
        with TemporaryDirectory() as directory:
            f, d = [Path(directory) / name for name in ("speech_full_timeline.json", "speech_debug_timeline.json")]
            for p, t in [(f, full), (d, debug)]: p.write_text(json.dumps(asdict(t), ensure_ascii=False), encoding="utf-8")
            result = subprocess.run([sys.executable, str(ROOT / "scripts/map_timeline.py"), "--timeline", str(f), "--debug-timeline", str(d)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(Timeline.load(f).metadata["visual_mapping"], Timeline.load(d).metadata["visual_mapping"])
            self.assertTrue(f.with_name("speech_full_visualization_report.json").is_file())
            self.assertTrue(d.with_name("speech_debug_visualization_report.json").is_file())

    def test_full_preprocess_integrates_mapping_once_and_supports_milestone4_gate(self):
        from backend.asr import ASRResult, ASRSegment, ASRWord
        from backend.preprocess import preprocess_audio
        source = fixture()
        s = source.segments[0]
        result = ASRResult("ko", .99, 5, [ASRSegment(s.text, s.start, s.end,
                           [ASRWord(w.text, w.start, w.end) for w in s.words])])
        def measured(t, waveform, config):
            t.normalization = deepcopy(source.normalization)
            for w, original in zip(t.segments[0].words, s.words):
                w.acoustic = deepcopy(original.acoustic)
            return t
        with TemporaryDirectory() as directory:
            audio = Path(directory) / "speech_full.wav"; audio.touch()
            output = Path(directory) / "speech_full_timeline.json"
            for skip in (False, True):
                with patch("backend.preprocess.transcribe_audio", return_value=result) as asr, patch("backend.audio_features.load_audio", return_value=object()) as load, patch("backend.audio_features.enrich_timeline", side_effect=measured) as features:
                    t = preprocess_audio(audio, output, skip_visual_mapping=skip)
                asr.assert_called_once(); load.assert_called_once(); features.assert_called_once()
                self.assertEqual(t.metadata["visual_mapping_enabled"], not skip)
                self.assertEqual("visual_mapping" in t.metadata, not skip)
                self.assertEqual(t.segments[0].text, s.text)


if __name__ == "__main__":
    unittest.main()
