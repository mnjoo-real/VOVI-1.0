"""Clone the accepted 56 tasks into an isolated Korean staged-review version."""
from copy import deepcopy
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.human_validation import digest
from scripts.prepare_human_validation import read, sha

VERSION = "milestone_5_7r"

def prepare():
    original = read(ROOT/"data/validation/milestone_5_7_review_set.json")
    before = {p:sha(ROOT/p) for p in original["protected_artifacts_sha256"]}
    if before != original["protected_artifacts_sha256"]: raise ValueError("Production differs from accepted review source")
    review = deepcopy(original)
    review.update(review_version=VERSION, workflow_version=VERSION, UI_language="ko", supersedes="5.7", parent_dataset_id=original["dataset_id"])
    review["questions"]["continuous_only_f0"]["clearly_voiced"] = ["clearly", "partly", "no", "cannot_judge"]
    review["questions"]["f0_disagreement"]["clearly_voiced"] = ["clearly", "partly", "no", "cannot_judge"]
    full = read(ROOT/"data/processed/speech_full_timeline.json")
    review["pitch_bounds"] = {"min":full["metadata"]["audio_features"]["fmin_hz"],"max":full["metadata"]["audio_features"]["fmax_hz"]}
    review["dataset_id"] = digest({"version":VERSION,"parent":original["dataset_id"],"questions":review["questions"],"bounds":review["pitch_bounds"]})
    review["reset"] = {"same_event_ids": [e["event_id"] for e in review["events"]] == [e["event_id"] for e in original["events"]],
                       "event_selection_changed":False,"clips_generated":0,"initial_completed":0,"initial_position":0,
                       "old_browser_storage": "preserved; never read by corrected workflow"}
    assert review["reset"]["same_event_ids"] and len(review["events"]) == 56
    for event in review["events"]:
        if not (ROOT/"data/validation"/event["clip"]["audio_path"]).is_file(): raise ValueError("Existing clip missing")
    destination = ROOT/"data/validation/milestone_5_7r_review_set.json"
    destination.write_text(json.dumps(review,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    if before != {p:sha(ROOT/p) for p in before}: raise RuntimeError("Production changed")
    print("milestone_5_7r: 56 unchanged events; all clips reused; old annotations/storage untouched; new initial completion 0/56")

if __name__ == "__main__": prepare()
