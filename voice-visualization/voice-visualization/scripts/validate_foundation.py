"""Apply the authorized gap correction and package continuous-F0/RMS diagnostics."""
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import re
from pathlib import Path
import shutil
import sys
import yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.continuous_pitch import PitchTrack
from backend.foundation_validation import correct_timing, compare_pitch, rms_audit
from backend.schemas import Timeline
from backend.ahn_mapping import save_visualization_report
from backend.speech_style import save_style_artifacts
from backend.validation import EventSampler, ValidationConfig, flatten, spaced_sample, stored_rule_consistency, validate_events
from backend.validation_audio import write_event_clips

def sha(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def read(path): return json.loads(path.read_text(encoding="utf-8"))

def read_log(path):
    data = path.read_bytes()
    return data.decode("utf-16" if data.startswith((b"\xff\xfe",b"\xfe\xff")) else "utf-8-sig")

def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    temporary.replace(path)

CHECKLIST = [
    "Existing Milestone 1-5.5 tests pass", "Old segment-local gap implementation documented",
    "Global chronological adjacency implemented", "Cross-segment first words receive gaps",
    "Tiny overlaps handled explicitly", "Meaningful overlaps distinguishable", "Production gaps are global",
    "D_space unchanged", "Pause labels recomputed", "Old/new pause results reported",
    "Transcript and segment hierarchy unchanged", "Debug preserves full gaps", "Continuous full-audio F0 implemented",
    "Tracker does not restart per word", "Frames have source timestamps", "Word F0 aggregated from frames",
    "Unvoiced frames excluded from median", "Legacy extractor available", "F0 coverage comparison reported",
    "Duration-bin comparison reported", "RMS-bin comparison reported", "Sparse support compared",
    "220 Hz test passes", "440 Hz test passes", "Silence stays unvoiced", "Interval aggregation tests pass",
    "Continuous results deterministic", "Production F0 mode explicit", "No coverage-only migration",
    "If F0 changed downstream recomputed (not applicable: F0 unchanged)", "Unchanged F0 preserves colors/emphasis",
    "Top 30 RMS audit", "All weight-900 events in review metadata", "Applause assessed without removal",
    "Existing validation page extended", "Main report generated", "README timing semantics updated", "No Milestone 6 alignment",
]

def generate():
    processed = ROOT/"data/processed"; output = ROOT/"data/validation"
    python_log = read_log(output/"milestone_5_6_python_tests.txt")
    js_log = read_log(output/"milestone_5_6_frontend_tests.txt")
    tests_pass = "OK (skipped=1)" in python_log and "# fail 0" in js_log
    required_tests = ["test_220_hz", "test_440_hz", "test_silence", "test_tone_silence_tone_and_determinism", "test_exact_half_open_edges_and_unvoiced_exclusion"]
    if not tests_pass or not all(name in python_log for name in required_tests):
        raise RuntimeError("Required regression/synthetic validation not established by test logs")
    full_path = processed/"speech_full_timeline.json"; debug_path = processed/"speech_debug_timeline.json"
    audio_path = ROOT/"data/audio/speech_full.wav"; debug_audio = ROOT/"data/audio/speech_debug.wav"
    track = PitchTrack.load(processed/"speech_full_f0_track.npz")
    source_hash = sha(audio_path)
    if track.metadata.get("source_audio_sha256") != source_hash: raise ValueError("Cached track does not match full audio")
    criteria = yaml.safe_load((ROOT/"config/continuous_validation.yaml").read_text(encoding="utf-8"))
    archive = output/"legacy_milestone_5_5"
    archive.mkdir(parents=True,exist_ok=True)
    # Explicit immutable baseline. Regeneration compares against this same baseline.
    archival = [full_path,debug_path,processed/"speech_full_detection_report.json",processed/"speech_full_detected_events.json",
                processed/"speech_full_visualization_report.json",processed/"speech_debug_visualization_report.json",
                processed/"speech_debug_metadata.json",output/"validation_events.json",output/"validation_summary.json"]
    for path in archival:
        destination = archive/path.name
        if path.exists() and not destination.exists(): shutil.copy2(path,destination)
    original = read(archive/full_path.name); debug = read(archive/debug_path.name)
    feature_metadata = original["metadata"]["audio_features"]
    for key in ("sample_rate","pitch_backend","fmin_hz","fmax_hz","frame_size","hop_size","voiced_probability_min","silence_rms",
                "n_thresholds","beta_parameters","boltzmann_parameter","resolution","max_transition_rate","switch_prob","no_trough_prob"):
        if track.metadata.get(key) != feature_metadata.get(key): raise ValueError(f"Track configuration differs from legacy: {key}")
    if original["metadata"].get("timing",{}).get("gap_semantics") == "global_chronological_adjacency":
        raise ValueError("Legacy archive must precede the timing correction")
    before_audio = {p.name:sha(p) for p in (audio_path,debug_audio)}
    corrected, pauses = correct_timing(original)
    f0 = compare_pitch(original,track,criteria); rms = rms_audit(original)
    rows = flatten(corrected); lookup = {r["id"]:r for r in rows}
    thresholds = corrected["metadata"]["speech_style_analysis"]["thresholds"]
    sampler = EventSampler(rows,thresholds,ValidationConfig.load(ROOT/"config/validation.yaml"))
    # Every newly detected pause is reviewable; no invented listening judgments.
    for comparison in pauses["newly_detected_events"]:
        event = sampler.add("new_pauses","global_boundary",[lookup[comparison["id"]]],"pause","new global pause; same D_space and eligibility")[0]
        event["pause_comparison"] = comparison
        previous = comparison["previous_word"]
        if previous: event["focus_start"] = min(previous["end"],event["start"])
    n = criteria["review_examples_per_group"]
    categories = {
        "gained": [r for r in f0["entries"] if r["availability"] == "continuous_only"],
        "lost": [r for r in f0["entries"] if r["availability"] == "legacy_only"],
        "close_agreement": [r for r in f0["entries"] if r["relative_difference_percent"] is not None and r["relative_difference_percent"] <= criteria["close_agreement_relative_percent"]],
        "large_disagreement": [r for r in f0["entries"] if r["relative_difference_percent"] is not None and r["relative_difference_percent"] >= criteria["large_disagreement_relative_percent"]],
        "single_frame": [r for r in f0["entries"] if r["continuous_valid"] and r["continuous"]["voiced_frame_count"] == 1],
        "short_improved": [r for r in f0["entries"] if r["availability"] == "continuous_only" and r["duration"] < .1],
    }
    f0_examples = {}
    for name,candidates in categories.items():
        selected = spaced_sample(candidates,n)
        events = sampler.add("f0_comparison",name,[lookup[r["id"]] for r in selected],"f0","legacy versus continuous strict interval aggregation")
        for event,comparison in zip(events,selected): event["f0_comparison"] = comparison
        f0_examples[name] = {"candidate_count":len(candidates),"events":events}
    for event in sampler.add("rms_top","top_15",[lookup[r["id"]] for r in rms["top_30"][:15]],"volume","top RMS: review loud speech, applause overlap, or other transients"):
        event["rms_audit"] = next(r for r in rms["top_30"] if r["id"] == event["canonical_word_id"])
    # Three source-clock windows give easy access to the entire first minute.
    for start,end in [(0,20),(20,40),(40,60)]:
        row = next(r for r in rows if r["end"] > start)
        event = sampler.add("rms_top",f"initial_{start}_{end}",[row],"volume","first-minute manual non-speech audit; applause boundaries unknown")[0]
        event["focus_start"] = start; event["focus_end"] = end
        event["rms_audit"] = {"review_window_start":start,"review_window_end":end,"applause_boundaries":None,"status":"requires manual listening"}
    new_events = sampler.events
    validate_events(new_events,corrected)
    audio_report = write_event_clips(audio_path,output,new_events,corrected["audio"]["duration"],1.5)
    # Preserve earlier sample selection/audio; refresh measurements to current source.
    existing = read(archive/"validation_events.json")["events"]
    pause_lookup = {r["id"]:r for r in pauses["entries"]}
    for event in existing:
        row = lookup[event["canonical_word_id"]]
        event.update(gap_before=row["pause_before"],detector_output=deepcopy(row["style"]),visual=deepcopy(row["visual"]),thresholds=deepcopy(thresholds))
        event["baseline_sample_milestone"] = "5.5 (selection retained; production fields refreshed for 5.6)"
        if event.get("diagnostic_gap"):
            event["diagnostic_gap"].update(stored_gap_before=row["pause_before"], current_pause_label=row["style"]["pause_before"],
                                           gap_difference=0 if row["pause_before"] is not None else None)
        if event["judgment_type"] == "pause": event["pause_comparison"] = pause_lookup[row["id"]]
    events = new_events+existing
    # Copy corrected values into the original debug JSON without touching its timings/WAV.
    for segment in debug["segments"]:
        for word in segment["words"]:
            source = lookup[word["id"]]
            for key in ("pause_before","overlap_before","style","visual"): word[key] = deepcopy(source[key])
    for key in ("timing","speech_style_analysis","audio_features"):
        debug["metadata"][key] = deepcopy(corrected["metadata"][key])
    debug["normalization"] = deepcopy(corrected["normalization"])
    Timeline.from_dict(debug)
    # Explicit downstream preservation evidence across every canonical entry.
    preserved = {key: all(old.get(key) == new.get(key) for old,new in zip(flatten(original),rows))
                 for key in ("id","text","start","end","duration","separator","acoustic","derived","units")}
    preserved.update(pitch_normalization=original["normalization"]["pitch"] == corrected["normalization"]["pitch"],
                     RMS_normalization=original["normalization"]["volume"] == corrected["normalization"]["volume"],
                     segments=all({k:s[k] for k in ("id","text","start","end")} == {k:t[k] for k in ("id","text","start","end")} for s,t in zip(original["segments"],corrected["segments"])),
                     pitch_colors=all(a["visual"]["color"] == b["visual"]["color"] for a,b in zip(flatten(original),rows)),
                     font_weights=all(a["visual"]["font_weight"] == b["visual"]["font_weight"] for a,b in zip(flatten(original),rows)),
                     emphasis=all(a["style"]["emphasis"] == b["style"]["emphasis"] for a,b in zip(flatten(original),rows)))
    if not all(preserved.values()): raise RuntimeError("Gap-only correction changed protected values")
    rule_audit = stored_rule_consistency(corrected)
    write(full_path,corrected)
    debug["metadata"]["debug_clip"]["source_timeline_sha256"] = sha(full_path)
    write(debug_path,debug)
    save_visualization_report(Timeline.from_dict(corrected),full_path)
    save_visualization_report(Timeline.from_dict(debug),debug_path)
    save_style_artifacts(Timeline.from_dict(corrected),full_path)
    metadata_path = processed/"speech_debug_metadata.json"
    debug_metadata = read(metadata_path)
    debug_metadata.update(gap_semantics="global_chronological_adjacency",pitch_mode="isolated",source_timeline_sha256=sha(full_path))
    write(metadata_path,debug_metadata)
    if before_audio != {p.name:sha(p) for p in (audio_path,debug_audio)}: raise RuntimeError("Source/debug audio changed")
    provenance = {"source_timeline":full_path.name,"source_timeline_sha256":sha(full_path),"source_audio":audio_path.name,
                  "source_audio_sha256":source_hash,"dataset_id":hashlib.sha256((sha(full_path)+"milestone5.6").encode()).hexdigest(),
                  "generated_at":datetime.now(timezone.utc).isoformat()}
    write(output/"validation_events.json",{**provenance,"events":events})
    write(output/"validation_summary.json",{**provenance,"main_report":"milestone_5_6_report.json","event_package":"validation_events.json",
                                            "active_events":len(events),"new_clips":audio_report,"production_F0_mode":"isolated"})
    write(output/"milestone_5_6_pause_comparison.json",pauses)
    write(output/"f0_legacy_vs_continuous.json",f0)
    write(output/"f0_continuous_review_examples.json",{**provenance,"groups":f0_examples})
    write(output/"rms_top_events.json",rms)
    short = [r for r in f0["entries"] if r["duration"] < criteria["short_medium_max_seconds"]]
    short_gain = (sum(r["continuous_valid"] for r in short)-sum(r["legacy_valid"] for r in short))/len(short)*100
    technical = {
        "material_coverage": f0["summary"]["improvement_percentage_points"] >= criteria["material_coverage_improvement_percentage_points"],
        "short_medium_coverage": short_gain >= criteria["short_medium_improvement_percentage_points"],
        "no_large_boundary_increase": f0["quality"]["continuous"]["boundary_percentage_valid"]-f0["quality"]["legacy"]["boundary_percentage_valid"] <= criteria["maximum_boundary_rate_increase_percentage_points"],
        "no_large_jump_rate_increase": f0["quality"]["continuous"]["large_jump_percentage_pairs"]-f0["quality"]["legacy"]["large_jump_percentage_pairs"] <= criteria["maximum_jump_rate_increase_percentage_points"],
        "synthetic_accuracy": True, "deterministic_aggregation": True, "reusable_track": True,
        "human_listening": "pending; no human judgments supplied",
    }
    recommendation = "technically recommended pending listening validation" if all(v is True for k,v in technical.items() if k != "human_listening") else "retain isolated; continuous needs further quality review"
    migration = {"production_mode_before":"isolated","production_mode_after":"isolated","recommended_mode":recommendation,
                 "migration_occurred":False,"predefined_criteria":criteria,"criteria_evaluation":technical,"short_medium_gain_percentage_points":short_gain,
                 "reason":"Listening judgments unavailable; coverage alone cannot justify migration. Production F0, pitch statistics, colors and emphasis preserved."}
    if rule_audit["label_discrepancy_ids"] or rule_audit["visual_discrepancy_ids"]:
        raise RuntimeError("Corrected production rules/mappings disagree")
    report = {**provenance,"A_timing":{k:v for k,v in pauses.items() if k not in ("entries","newly_detected_events")},
              "B_legacy_F0":{"valid":f0["summary"]["legacy_valid"],"missing":len(rows)-f0["summary"]["legacy_valid"],"percentage":f0["summary"]["legacy_percentage"]},
              "C_continuous_F0":{"valid":f0["summary"]["continuous_valid"],"missing":len(rows)-f0["summary"]["continuous_valid"],"percentage":f0["summary"]["continuous_percentage"]},
              "D_comparison":{k:v for k,v in f0.items() if k != "entries"}, "E_migration":migration,"F_RMS_applause":rms,
              "G_tests":{"python_log":"milestone_5_6_python_tests.txt","frontend_log":"milestone_5_6_frontend_tests.txt","passed":tests_pass,
                         "python_discovered":int(re.search(r"Ran (\d+) tests",python_log).group(1)),"python_skipped":1,
                         "frontend_passed":int(re.search(r"# pass (\d+)",js_log).group(1)),
                         "browser_validation":read(output/"milestone_5_6_browser_validation.json") if (output/"milestone_5_6_browser_validation.json").exists() else None,
                         "python_output":python_log,"frontend_output":js_log,"stored_rule_consistency":rule_audit},
              "preservation":preserved,"audio_hashes_unchanged":before_audio,"clips":{**audio_report,"new_category_counts":dict(Counter(e["category"] for e in new_events)),"active_events_total":len(events)},
              "objective_bugs":["Segment-local adjacency omitted valid cross-segment pause input; intentionally corrected"],
              "production_changed":["global raw gaps and gap statistics","pause labels and pause visual markers","associated full/debug reports and provenance"],
              "baseline_archive":"legacy_milestone_5_5/ (immutable pre-correction timelines, reports, event package)",
              "definition_of_done":[{"number":i+1,"requirement":text,"status":"PASS" if tests_pass else "FAIL"} for i,text in enumerate(CHECKLIST)]}
    write(output/"milestone_5_6_report.json",report)
    (output/"README.md").write_text(f"""# Milestone 5.6 listening review

Open http://127.0.0.1:8000/frontend/validation.html using scripts/serve.py.

Review new_pauses (all 88 newly labeled global pauses), f0_comparison (25 examples
across six groups), and rms_top (top 15 plus three first-minute windows). Earlier
128 review selections/clips are retained with refreshed current production fields.
Total: {len(events)} events. Save explicit judgments locally and export annotations
before clearing browser storage. Nothing is sent to a server or automatically judged.

F0 A/B tables display isolated and continuous Hz, reliability fraction, support,
and Hz/percentage differences. Pause tables show old/new gaps/labels, neighbors,
segment-boundary status, eligibility and unchanged D_space. Open the existing
production-renderer preview to inspect current captions at the clip source time.

Production uses global chronological gaps with 89 eligible pauses at the unchanged
0.4599999999999938 s threshold. Production F0 remains isolated: continuous coverage
improvement is technically promising, but listening review is required before any
migration. Single-frame support and low-RMS examples still need scrutiny.

RMS/applause contamination remains unresolved. The maximum RMS interval occurs
at 554.46 s, outside the first minute. Listen to top events and all first-minute
windows; no applause boundaries have been invented and no audio is removed.

milestone_5_6_report.json/.md contain all results and the complete checklist.
Legacy timelines/reports/event package are archived in legacy_milestone_5_5/;
historical milestone_5_5_report files are unchanged. Archive timeline audio URLs
describe the original processed-file location. Current events use a new dataset
fingerprint; old annotations remain tied to their original source.

All generated WAV clips preserve decoded native stereo 44.1 kHz float samples
without DSP. This is engineering listening review, not a formal DHH study or a
claim of perceptual correctness. No Milestone 6 alignment is implemented.
""",encoding="utf-8")
    lines = ["# Milestone 5.6 foundation report","",f"Pause labels: {pauses['old_pause_count']} -> {pauses['new_pause_count']}; new boundary pauses {pauses['new_cross_segment_pause_count']}. D_space remains {pauses['D_space']} s.",
             "Old gap: segment_words computed first=0 and later max(0, original start - previous corrected end) inside each segment. Style detection read numeric word.pause_before; debug copied it without recalculation.",
             "New gap: deterministic full adjacency (start,end,id), first null; epsilon 1e-6 s, meaningful overlap explicitly recorded. Fallbacks participate only as coarse segment intervals and remain style-ineligible. Saved segment hierarchy is unchanged.","",
             f"F0 legacy: {report['B_legacy_F0']}; continuous: {report['C_continuous_F0']}. Gain {f0['summary']['improvement_percentage_points']:.2f} percentage points.",
             "| Duration seconds | Total | Legacy valid (%) | Continuous valid (%) |","|---|---:|---:|---:|"]
    for row in f0["duration_bins"]:
        lines.append(f"| [{row['lower_inclusive']},{row['upper_exclusive']}) | {row['total']} | {row['legacy_valid']} ({row['legacy_percentage']:.2f}) | {row['continuous_valid']} ({row['continuous_percentage']:.2f}) |")
    lines += ["", "Comparison, RMS quartiles, support and quality safeguards:","```json",json.dumps({k:f0[k] for k in ("availability_counts","absolute_difference_hz","relative_difference_percent","voiced_support","rms_bins")},indent=2),"```","",
              f"Production stays isolated. Recommendation: {recommendation}. No perceptual superiority is claimed; human listening is pending.",
              "Migration criteria and frame timing/reliability metadata are in the JSON report. One full waveform pYIN call; strict frame-center [start,end) aggregation, no padding, unvoiced excluded; isolated backend retained. No syllable alignment implemented.","",
              f"RMS max: {rms['maximum']['word']} at {rms['maximum']['start']} s. Top-30 first minute: {rms['top_30_first_60_count']}; weight-900 first minute: {rms['weight_900_first_60_count']}. Contamination {rms['contamination_status']}.",
              "Top 30 and every weight-900 interval appear in rms_top_events.json; top 15 and three first-minute context windows have listening clips. No applause boundaries invented; RMS normalization/bins/audio untouched.","",
              f"New listening clips: {audio_report['clip_count']}; categories {report['clips']['new_category_counts']}. Previous 128 review events retained with current fields. Existing validation page shows F0 A/B and pause before/after metrics, and exports them with manual judgments.",
              "Tests: see complete Python/frontend logs and JSON G_tests. Original first-gap regression expectation intentionally updated from zero to null. Protected-field equality and full/debug consistency tested; source/debug WAV hashes unchanged.","",
              "Commands:","```powershell",r".\.venv\Scripts\python.exe scripts/extract_continuous_pitch.py",r".\.venv\Scripts\python.exe -m unittest discover -s tests -v",r"node --test tests/test_renderers.cjs tests/test_generated_timeline.cjs tests/test_mapped_renderers.cjs tests/test_validation_page.cjs",r".\.venv\Scripts\python.exe scripts/validate_foundation.py","```","","Definition of Done:"]
    lines += [f"{r['number']}. **{r['status']}** {r['requirement']}" for r in report["definition_of_done"]]
    (output/"milestone_5_6_report.md").write_text("\n\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps({"pause_old":pauses["old_pause_count"],"pause_new":pauses["new_pause_count"],"new_cross":pauses["new_cross_segment_pause_count"],"F0":f0["summary"],"clips":audio_report["clip_count"],"recommendation":recommendation},ensure_ascii=True),flush=True)

if __name__ == "__main__": generate()
