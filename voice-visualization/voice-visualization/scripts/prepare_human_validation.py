"""Prepare a minimal deduplicated listening set from accepted cached analysis."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.human_validation import digest, select_review
from backend.validation_audio import write_event_clips

def read(path): return json.loads(Path(path).read_text(encoding="utf-8"))
def sha(path):
    with path.open("rb") as stream: return hashlib.file_digest(stream,"sha256").hexdigest()
def protected_hashes():
    paths = [*ROOT.glob("data/processed/*"),*ROOT.glob("data/audio/*"),*ROOT.glob("config/*.yaml"),ROOT/"frontend/app.js",ROOT/"frontend/style.css"]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in paths if p.is_file()}

def prepare():
    output = ROOT/"data/validation"; before = protected_hashes()
    previous_path = output/"milestone_5_7_review_set.json"
    previous = read(previous_path) if previous_path.exists() else None
    full = read(ROOT/"data/processed/speech_full_timeline.json")
    config = yaml.safe_load((ROOT/"config/human_validation.yaml").read_text(encoding="utf-8"))
    review = select_review(full,read(output/"f0_legacy_vs_continuous.json"),read(output/"milestone_5_6_pause_comparison.json"),config)
    technical = read(output/"milestone_5_6_report.json")
    if technical["source_timeline_sha256"] != sha(ROOT/"data/processed/speech_full_timeline.json"):
        raise ValueError("Accepted technical report does not match production timeline")
    review.update(source_timeline="speech_full_timeline.json",source_timeline_sha256=technical["source_timeline_sha256"],
                  source_audio="speech_full.wav",technical_criteria=technical["E_migration"]["criteria_evaluation"],
                  technical_coverage={"legacy":technical["B_legacy_F0"],"continuous":technical["C_continuous_F0"]})
    cached = {e["event_id"]:e for e in previous["events"]} if previous and previous["source_timeline_sha256"] == review["source_timeline_sha256"] and previous["config"] == config and previous["protected_artifacts_sha256"] == before else {}
    existing = read(output/"validation_events.json")["events"]; pending = []; reused = 0
    for event in review["events"]:
        desired_start = max(0,event["focus_start"]-config["context_seconds"])
        desired_end = min(full["audio"]["duration"],event["focus_end"]+config["context_seconds"])
        matches = [e["clip"] for e in existing if e["canonical_word_id"] == event["canonical_id"] and
                   e["clip"]["source_start"] <= desired_start+1/44100 and e["clip"]["source_end"] >= desired_end-1/44100 and
                   (output/e["clip"]["audio_path"]).is_file()]
        if matches:
            event["clip"] = min(matches,key=lambda c:(c["duration"],c["audio_path"])).copy(); event["clip_reused"] = True; reused += 1
        else:
            event.update(category="human_review",subgroup="milestone_5_7"); event["clip_reused"] = False
            prepared = cached.get(event["event_id"])
            if prepared and (output/prepared["clip"]["audio_path"]).is_file():
                event["clip"] = prepared["clip"].copy()
            else: pending.append(event)
    if pending: write_event_clips(ROOT/"data/audio/speech_full.wav",output,pending,full["audio"]["duration"],config["context_seconds"])
    for event in review["events"]:
        event["audio_clip"] = event["clip"]
        if not (output/event["clip"]["audio_path"]).is_file() or not 0 <= event["start"] < event["end"] <= full["audio"]["duration"]:
            raise ValueError("Review event references unavailable audio or invalid timing")
    review["clip_counts"] = {"reused":reused,"newly_generated":len(review["events"])-reused,"unique_tasks":len(review["events"])}
    review["dataset_id"] = digest({"events":review["events"],"config":config,"source":review["source_timeline_sha256"],"questions":review["questions"]})
    if protected_hashes() != before: raise RuntimeError("Protected production artifact changed during preparation")
    review["protected_artifacts_sha256"] = before
    (output/"milestone_5_7_review_set.json").write_text(json.dumps(review,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"unique":len(review["events"]),"categories":review["category_counts"],"clips":review["clip_counts"],"generated_this_run":len(pending),"production_unchanged":True}),flush=True)
    return review

if __name__ == "__main__": prepare()
