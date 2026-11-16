from copy import deepcopy
import json
from pathlib import Path
import unittest
from backend.human_validation_reset import VERSION, validate_reset, analyze_reset

ROOT = Path(__file__).resolve().parents[1]
def read(name):return json.loads((ROOT/"data/validation"/name).read_text(encoding="utf-8"))

class HumanResetTests(unittest.TestCase):
    def setUp(self):self.review=read("milestone_5_7r_review_set.json")
    def export(self):
        events=[]
        for e in self.review["events"]:
            judgments={k:options[0] for c in e["categories"] for k,options in self.review["questions"][c].items()}
            if "f0_disagreement" in e["categories"]:judgments["estimate_preference"]="estimate_a" if e["estimate_order"][0]=="continuous" else "estimate_b"
            events.append(dict(event_id=e["event_id"],canonical_id=e["canonical_id"],categories=e["categories"],estimate_order=e["estimate_order"],judgments=judgments,
                               submitted=True,note="Synthetic unit test only",stages=dict(voicing_submitted=True,pitch_values_revealed=True),reference_tone_usage=[]))
        return dict(review_version=VERSION,workflow_version=VERSION,UI_language="ko",dataset_id=self.review["dataset_id"],selected_unique=56,events=events)
    def test_same_events_transcript_values_order_clips_and_separate_dataset(self):
        old=read("milestone_5_7_review_set.json")
        self.assertEqual(old["events"],self.review["events"])
        self.assertNotEqual(old["dataset_id"],self.review["dataset_id"])
        self.assertEqual(len(self.review["events"]),56)
        self.assertEqual(self.review["config"],old["config"])
    def test_version_rejection_and_valid_staged_export(self):
        export=self.export();validate_reset(self.review,export)
        export["review_version"]="5.7"
        with self.assertRaises(ValueError):validate_reset(self.review,export)
    def test_stage_bypass_rejected_and_partial_not_positive(self):
        export=self.export();a=next(a for a in export["events"] if "continuous_only_f0" in a["categories"])
        a["stages"]["pitch_values_revealed"]=False
        with self.assertRaises(ValueError):validate_reset(self.review,export)
        del a["judgments"]["f0_plausibility"];a["submitted"]=False
        result=analyze_reset(self.review,export)
        self.assertEqual(result["completed"],55)
        self.assertEqual(result["continuous_only"]["counts"]["plausible"],11)
    def test_voicing_uncertain_excluded_and_no_voicing_rejection_counted(self):
        export=self.export();entries=[a for a in export["events"] if "continuous_only_f0" in a["categories"]]
        entries[0]["judgments"]["clearly_voiced"]="cannot_judge"
        entries[1]["judgments"].update(clearly_voiced="no",f0_plausibility="clearly_implausible")
        result=analyze_reset(self.review,export)
        self.assertEqual(result["continuous_only"]["judgeable"],11)
        self.assertEqual(result["continuous_only"]["counts"]["clearly_implausible"],1)
        self.assertEqual(result["continuous_only"]["counts"]["cannot_judge"],0)
        self.assertEqual(result["continuous_only"]["judgeability_filtered_counts"]["cannot_judge"],1)
        self.assertIn(entries[0]["event_id"],result["judgeability_excluded_event_ids"])
    def test_correct_reference_frequency_and_invalid_frequency(self):
        export=self.export();a=next(a for a in export["events"] if "continuous_only_f0" in a["categories"])
        e=next(e for e in self.review["events"] if e["event_id"]==a["event_id"])
        a["reference_tone_usage"]=[dict(estimate="continuous",frequency_hz=e["continuous_f0_hz"])]
        validate_reset(self.review,export)
        a["reference_tone_usage"][0]["frequency_hz"]=0
        with self.assertRaises(ValueError):validate_reset(self.review,export)
    def test_pending_and_production_readonly(self):
        before=deepcopy(self.review);result=analyze_reset(self.review)
        self.assertEqual(result["status"],"HUMAN REVIEW NOT COMPLETED")
        self.assertEqual(result["completed"],0);self.assertEqual(self.review,before)
        from scripts.prepare_human_validation import sha
        for path,value in self.review["protected_artifacts_sha256"].items():
            archived=ROOT/"data/validation/milestone_5_8_isolated_archive"/path
            if not archived.exists():
                archived=ROOT/'data/validation/milestone_6_pre_alignment_archive'/path
            self.assertEqual(sha(archived if archived.exists() else ROOT/path),value)

if __name__=="__main__":unittest.main()
