from copy import deepcopy
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from backend.validation import (ValidationConfig, analyze_timeline, chronological_gaps,
                                clip_bounds, flatten, punctuation_collisions, stored_rule_consistency, validate_events)
from backend.validation_audio import safe_filename, write_event_clips
from backend.ahn_mapping import apply_visual_mapping
from scripts.analyze_validation import generate
from test_visual_mapping import fixture

ROOT = Path(__file__).resolve().parents[1]


def full_fixture():
    t=fixture(); t.metadata["audio_features"]={"sample_rate":16000,"frame_size":1024,
        "fmin_hz":65,"fmax_hz":600,"voiced_probability_min":.5,"silence_rms":0}
    apply_visual_mapping(t)
    return asdict(t)


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.config=ValidationConfig.load(ROOT/"config/validation.yaml")

    def test_global_gaps_same_and_cross_segment_are_read_only(self):
        rows=[dict(id="c",text="C",start=2,end=2.5,segment_id="s2",pause_before=0),
              dict(id="a",text="A",start=0,end=.5,segment_id="s1",pause_before=0),
              dict(id="b",text="B",start=.7,end=1,segment_id="s1",pause_before=.2)]
        before=deepcopy(rows); result=chronological_gaps(rows)["entries"]
        self.assertEqual([g["word_id"] for g in result],["a","b","c"])
        self.assertIsNone(result[0]["diagnostic_global_gap_before"])
        self.assertAlmostEqual(result[1]["diagnostic_global_gap_before"],.2)
        self.assertEqual(result[2]["diagnostic_global_gap_before"],1)
        self.assertTrue(result[2]["segment_boundary"])
        self.assertEqual(result[2]["stored_gap_before"],0)
        self.assertEqual(rows,before)

    def test_global_gaps_overlap_missing_and_tiny_negative(self):
        rows=[dict(id="a",start=0,end=1,segment_id="s"),dict(id="b",start=1-1e-8,end=2,segment_id="s"),
              dict(id="c",start=1.8,end=2.4,segment_id="s2"),dict(id="d",start=None,end=3,segment_id="s3")]
        result=chronological_gaps(rows)
        self.assertEqual(result["entries"][1]["diagnostic_global_gap_before"],0)
        self.assertEqual(result["entries"][1]["reason"],"tiny_negative_clamped")
        self.assertIsNone(result["entries"][2]["diagnostic_global_gap_before"])
        self.assertAlmostEqual(result["entries"][2]["signed_temporal_gap"],-.2)
        self.assertEqual(result["invalid_timestamps"][0]["word_id"],"d")
        self.assertIsNone(result["invalid_timestamps"][0]["diagnostic_global_gap_before"])

    def test_config_and_clip_bounds(self):
        with self.assertRaises(ValueError):replace(self.config,context_seconds=-1)
        with self.assertRaises(ValueError):replace(self.config,duration_edges_seconds=[.5,.1])
        self.assertEqual(clip_bounds(.2,.5,10,1.5),(0,2))
        self.assertEqual(clip_bounds(9,9.8,10,1.5),(7.5,10))
        self.assertEqual(clip_bounds(4,4.5,10,1.5),(2.5,6))
        for values in [(-1,1,10),(1,11,10),(2,1,10)]:
            with self.assertRaises(ValueError):clip_bounds(*values)

    def test_sampling_determinism_ids_and_no_production_mutation(self):
        full=full_fixture();before=deepcopy(full)
        with patch("backend.audio_features.extract_pitch",side_effect=AssertionError("diagnostics cannot extract pitch")),patch("backend.speech_style.apply_speech_styles",side_effect=AssertionError("diagnostics cannot detect")):
            one=analyze_timeline(full,None,self.config);two=analyze_timeline(full,None,self.config)
        self.assertEqual([e["event_id"] for e in one["events"]],[e["event_id"] for e in two["events"]])
        self.assertEqual(full,before)
        validate_events(one["events"],full)
        ids={r["id"] for r in flatten(full)}
        self.assertTrue(all(e["canonical_word_id"] in ids for e in one["events"]))
        bad=deepcopy(one["events"]);bad[0]["canonical_word_id"]="nonexistent"
        with self.assertRaises(ValueError):validate_events(bad,full)

    def test_f0_reasons_duration_rms_and_counterfactuals_are_explicit(self):
        result=analyze_timeline(full_fixture(),None,self.config);f=result["report"]["A_f0"]
        self.assertEqual((f["valid_count"],f["missing_count"]),(2,1))
        self.assertEqual(sum(b["total_words"] for b in f["duration_bins"]),3)
        self.assertEqual(sum(b["total_words"] for b in f["rms_groups"]),3)
        self.assertIn("cause_unknown",result["f0_entries"][2]["observed_reason"])
        self.assertIn("DIAGNOSTIC COUNTERFACTUAL",result["report"]["C_rms"]["quantile_counterfactual"]["label"])
        self.assertFalse(result["report"]["production_behavior_changed"])
        self.assertEqual(result["report"]["D_detection"]["sample_counts"]["emphasis"],1)

    def test_empty_f0_and_rms_populations_do_not_invent_values(self):
        full=full_fixture()
        for s in full["segments"]:
            for w in s["words"]:
                w["acoustic"]={"rms":None,"f0_hz":None,"voiced_fraction":0,"frame_count":0,"voiced_frame_count":0,"status":"invalid_interval"}
                w["style"]={"extension":False,"emphasis":False,"pause_before":False}
        result=analyze_timeline(full,None,self.config)
        self.assertEqual(result["report"]["A_f0"]["valid_count"],0)
        self.assertIsNone(result["report"]["C_rms"]["distribution"]["quantiles"]["0.5"])

    def test_rule_consistency_audit_identifies_discrepancies_without_correction(self):
        from backend.schemas import Timeline
        from backend.speech_style import SpeechStyleConfig, apply_speech_styles
        full=Timeline.from_dict(full_fixture())
        apply_speech_styles(full,SpeechStyleConfig.load(ROOT/"config/speech_style.yaml"))
        apply_visual_mapping(full)
        data=asdict(full);audit=stored_rule_consistency(data)
        self.assertEqual(audit["label_discrepancy_ids"],[])
        self.assertEqual(audit["visual_discrepancy_ids"],[])
        data["segments"][0]["words"][0]["visual"]["color"]="#112233"
        data["segments"][0]["words"][0]["style"]["emphasis"]=True
        before=deepcopy(data);audit=stored_rule_consistency(data)
        self.assertIn("a",audit["label_discrepancy_ids"])
        self.assertIn("a",audit["visual_discrepancy_ids"])
        self.assertEqual(data,before)

    def test_punctuation_collision_criteria_preserve_lexical_text(self):
        rows=[dict(id="a",text="really!",start=1,visual={"emphasis_marker":"!"}),
              dict(id="b",text="next,",start=2,visual={"pause_before_marker":"…"})]
        before=deepcopy(rows);events=punctuation_collisions(rows)
        self.assertEqual(len(events),2)
        self.assertIn("duplicate_lexical_and_emphasis_marker",events[0]["reasons"])
        self.assertEqual(rows,before)

    def test_batched_native_stereo_clips_preserve_exact_samples_and_bounds(self):
        rate=8000; samples=np.column_stack([np.linspace(-.5,.5,rate,dtype=np.float32),np.linspace(.4,-.4,rate,dtype=np.float32)])
        events=[dict(event_id="near:bad?",subgroup="near_threshold",start=.05,end=.1,focus_start=.05,focus_end=.1),
                dict(event_id="second",subgroup="f0_low",start=.8,end=.9,focus_start=.8,focus_end=.9)]
        self.assertNotRegex(safe_filename(events[0]),r'[<>:"/\\|?*]')
        with TemporaryDirectory() as directory:
            source=Path(directory)/"source.wav";sf.write(source,samples,rate,subtype="FLOAT")
            before=hashlib.sha256(source.read_bytes()).hexdigest()
            report=write_event_clips(source,Path(directory)/"validation",events,1,.2)
            self.assertEqual(report["decode_passes"],1)
            for e in events:
                clip=e["clip"];wav,actual_rate=sf.read(Path(directory)/"validation"/clip["audio_path"],dtype="float32",always_2d=True)
                first,last=round(clip["source_start"]*rate),round(clip["source_end"]*rate)
                np.testing.assert_array_equal(wav,samples[first:last])
                self.assertEqual(actual_rate,rate);self.assertEqual(wav.shape[1],2)
                self.assertGreaterEqual(clip["source_start"],0);self.assertLessEqual(clip["source_end"],1)
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),before)

    def test_generator_writes_valid_package_and_protects_inputs(self):
        full=full_fixture()
        with TemporaryDirectory() as directory:
            root=Path(directory);source=root/"speech_full.wav";timeline=root/"speech_full_timeline.json";output=root/"validation"
            sf.write(source,np.zeros((8000*5,2),dtype=np.float32),8000,subtype="FLOAT")
            full["audio"]["src"]="speech_full.wav"
            timeline.write_text(json.dumps(full,ensure_ascii=False),encoding="utf-8")
            before=hashlib.sha256(timeline.read_bytes()).hexdigest()
            result=generate(timeline,source,None,output,ROOT/"config/validation.yaml")
            self.assertEqual(hashlib.sha256(timeline.read_bytes()).hexdigest(),before)
            package=json.loads((output/"validation_events.json").read_text(encoding="utf-8"))
            self.assertTrue(package["protected_inputs_unchanged"])
            validate_events(package["events"],full)
            self.assertTrue(all((output/e["clip"]["audio_path"]).is_file() for e in package["events"]))
            for event in package["events"]:
                if event["category"] in ("extension", "emphasis", "pause", "near_threshold", "visual"):
                    self.assertEqual(Path(event["clip"]["audio_path"]).parts[:2],("audio",event["category"]))
            self.assertTrue((output/"milestone_5_5_report.md").is_file())
            self.assertTrue((output/"near_threshold_examples.json").is_file())
            with self.assertRaises(ValueError):generate(timeline,source,None,root,ROOT/"config/validation.yaml")


if __name__=="__main__":unittest.main()
