from copy import deepcopy
import json
from pathlib import Path
import unittest
import yaml
from backend.human_validation import QUESTIONS, select_review, validate_annotations, analyze_human

ROOT = Path(__file__).resolve().parents[1]
def read(path):
    # Historical review sampling must remain pinned to the reviewed isolated source.
    archived=ROOT/"data/validation/milestone_5_8_isolated_archive"/path
    return json.loads((archived if archived.exists() else ROOT/path).read_text(encoding="utf-8"))

class HumanValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.review = read("data/validation/milestone_5_7_review_set.json")

    def export(self):
        review = self.review
        events = []
        for event in review["events"]:
            judgments = {key:options[0] for c in event["categories"] for key,options in QUESTIONS[c].items()}
            if "f0_disagreement" in event["categories"]:
                judgments["estimate_preference"] = "estimate_a" if event["estimate_order"][0] == "continuous" else "estimate_b"
            events.append({"event_id":event["event_id"],"canonical_id":event["canonical_id"],"categories":event["categories"],
                           "estimate_order":event["estimate_order"],"judgments":judgments,"note":"Synthetic test only; never written as human results","submitted":True})
        return {"review_version":"5.7","dataset_id":review["dataset_id"],"events":events}

    def test_selection_deterministic_counts_dedup_and_input_immutability(self):
        full = read("data/processed/speech_full_timeline.json")
        comparison = read("data/validation/f0_legacy_vs_continuous.json")
        pauses = read("data/validation/milestone_5_6_pause_comparison.json")
        config = yaml.safe_load((ROOT/"config/human_validation.yaml").read_text(encoding="utf-8"))
        before = deepcopy(full)
        a = select_review(full,comparison,pauses,config); b = select_review(full,comparison,pauses,config)
        self.assertEqual(a,b); self.assertEqual(full,before)
        self.assertTrue(50 <= len(a["events"]) <= 60)
        self.assertEqual(a["category_counts"],config["counts"])
        self.assertEqual(len({e["canonical_id"] for e in a["events"]}),len(a["events"]))
        self.assertTrue(any(len(e["categories"]) > 1 for e in a["events"]))
        self.assertEqual([e["canonical_id"] for e in a["events"]],[e["canonical_id"] for e in self.review["events"]])

    def test_ids_timestamps_existing_clips_and_all_900(self):
        full = read("data/processed/speech_full_timeline.json")
        words = {w["id"]:w for s in full["segments"] for w in s["words"]}
        expected = {key for key,w in words.items() if w["visual"]["font_weight"] == 900}
        actual = {e["canonical_id"] for e in self.review["events"] if "weight_900" in e["categories"]}
        self.assertEqual(expected,actual)
        for event in self.review["events"]:
            self.assertIn(event["canonical_id"],words)
            self.assertTrue(0 <= event["start"] < event["end"] <= full["audio"]["duration"])
            self.assertTrue((ROOT/"data/validation"/event["clip"]["audio_path"]).is_file())
            self.assertLessEqual(event["clip"]["source_start"],event["focus_start"])
            self.assertGreaterEqual(event["clip"]["source_end"],event["end"])

    def test_valid_judgments_notes_and_invalid_category(self):
        export = self.export(); result = validate_annotations(self.review,export)
        self.assertTrue(all(a["complete"] for a in result)); self.assertEqual(result[0]["note"],export["events"][0]["note"])
        export["events"][0]["judgments"]["invented"] = "plausible"
        with self.assertRaises(ValueError): validate_annotations(self.review,export)

    def test_duplicate_unknown_fingerprint_and_ab_mismatch(self):
        for kind in ("duplicate","unknown","fingerprint","ab"):
            export = self.export()
            if kind == "duplicate": export["events"].append(export["events"][0])
            elif kind == "unknown": export["events"][0]["event_id"] = "missing"
            elif kind == "fingerprint": export["dataset_id"] = "wrong"
            else: export["events"][0]["estimate_order"] = list(reversed(export["events"][0]["estimate_order"]))
            with self.subTest(kind=kind),self.assertRaises(ValueError): validate_annotations(self.review,export)

    def test_clear_success_no_production_mutation(self):
        review = deepcopy(self.review); before = deepcopy(review)
        result = analyze_human(review,self.export())
        self.assertEqual(result["recommendation"],"RECOMMEND_MIGRATION_TO_CONTINUOUS")
        self.assertFalse(result["production_changed"]); self.assertEqual(review,before)
        self.assertEqual(result["continuous_only"]["plausible_rate"],1)

    def test_clear_continuous_failure(self):
        export = self.export()
        for a in export["events"]:
            if "continuous_only_f0" in a["categories"]: a["judgments"]["f0_plausibility"] = "clearly_implausible"
            if "f0_disagreement" in a["categories"]: a["judgments"]["estimate_preference"] = "estimate_a" if a["estimate_order"][0] == "legacy" else "estimate_b"
        result = analyze_human(self.review,export)
        self.assertEqual(result["recommendation"],"KEEP_ISOLATED")
        self.assertEqual(result["disagreement_preference"]["legacy_preferred"],8)

    def test_insufficient_completion_and_drafts(self):
        export = self.export(); export["events"] = export["events"][:50]
        result = analyze_human(self.review,export)
        self.assertEqual(result["status"],"INSUFFICIENT HUMAN VALIDATION")
        self.assertEqual(result["recommendation"],"MORE_VALIDATION_REQUIRED")
        export = self.export(); export["events"][0]["submitted"] = False
        self.assertEqual(analyze_human(self.review,export)["completed"],55)
        export["events"][1]["judgments"] = {}
        self.assertEqual(analyze_human(self.review,export)["completed"],54)

    def test_cannot_judge_ambiguous_comparison_and_no_annotations(self):
        export = self.export()
        for a in export["events"]:
            if "continuous_only_f0" in a["categories"]: a["judgments"]["f0_plausibility"] = "cannot_judge"
            if "f0_disagreement" in a["categories"]: a["judgments"]["estimate_preference"] = "cannot_judge"
        result = analyze_human(self.review,export)
        self.assertIsNone(result["continuous_only"]["plausible_rate"])
        self.assertEqual(result["recommendation"],"MORE_VALIDATION_REQUIRED")
        self.assertEqual(analyze_human(self.review)["status"],"HUMAN REVIEW NOT COMPLETED")

    def test_both_plausible_does_not_force_method_winner(self):
        export = self.export()
        for a in export["events"]:
            if "f0_disagreement" in a["categories"]: a["judgments"]["estimate_preference"] = "both_plausible"
        result = analyze_human(self.review,export)
        self.assertEqual(result["disagreement_preference"]["both_plausible"],8)
        self.assertEqual(result["disagreement_preference"]["continuous_preferred"],0)

if __name__ == "__main__": unittest.main()
