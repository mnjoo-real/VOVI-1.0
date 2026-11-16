"""Create read-only Milestone 5.5 reports and event-centered listening clips."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.schemas import Timeline
from backend.validation import ValidationConfig, analyze_timeline, validate_events
from backend.validation_audio import write_event_clips


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def review_readme():
    return """# Milestone 5.5 manual validation

Run the range-enabled replay server from the repository root:

```powershell
.\\.venv\\Scripts\\python.exe scripts/serve.py --port 8000 --bind 127.0.0.1
```

Open http://127.0.0.1:8000/frontend/validation.html. No database or server writes are used.

1. Review **emphasis** first (all detected examples), then the **extension** sample.
2. Review **pause** and large gaps. A global-gap counterfactual is not a production pause label.
3. Review **F0** examples, especially missing pitch with substantial RMS and short words.
4. Review **RMS** examples across the four current weights.
5. Finish with **near-threshold negatives**; equality does not pass strict production comparisons.

Start with 3-5 events per group if time is limited; a first pass should take about 15-25 minutes. Add more uncertain events later. Audio includes approximately 1.5 seconds of context before/after the word (or before a pause interval), bounded by the original recording. Replay before judging. The optional production-renderer preview uses the unchanged full timeline at the clip's source time.

Choose an explicit judgment, add an optional note, and click **Save judgment**. Entries remain unannotated until you save them. Your browser caches saved judgments for this dataset; **Export annotations** downloads validation_annotations.json. Export before clearing browser storage or changing browsers. Annotation exports include canonical IDs, original times, automatic outputs, raw acoustics, mapped visuals, thresholds, clip bounds, and the dataset fingerprint. No judgment retunes a detector or alters a timeline.

This is engineering/perceptual sanity validation, **not a formal DHH user study**. Counts are not accuracy scores. The sample is deterministic and intentionally enriched for extremes/near-threshold cases; it is not a random research sample. Correlation with duration or RMS does not establish the cause of unavailable F0. Segment-fallback entries and low voiced support remain explicit.

Production thresholds, RMS bins, pitch colors, labels, transcript, and source/debug audio are protected by SHA-256 checks. Global gaps and quartile weights are DIAGNOSTIC COUNTERFACTUALS only. A compilation WAV was deemed unnecessary: the category-indexed event clips already expose every channel without introducing a concatenated pseudo-stimulus. No Milestone 6 work is included.
"""


def markdown_report(report):
    f0, pause, rms = report["A_f0"], report["B_pause"], report["C_rms"]
    lines = ["# Milestone 5.5 diagnostic report", "", "Diagnostics only; no production parameters, labels, measurements, or mappings were changed.", "",
             f"F0: {f0['valid_count']}/{f0['total_entries']} valid ({f0['valid_percentage']:.2f}%); {f0['missing_count']} missing ({f0['missing_percentage']:.2f}%).", "",
             "| Duration interval (seconds) | Total | Valid F0 | Valid % |", "|---|---:|---:|---:|"]
    for b in f0["duration_bins"]:
        pct=b["valid_percentage"]
        lines.append(f"| [{b['lower_inclusive']}, {b['upper_exclusive'] if b['upper_exclusive'] is not None else 'infinity'}) | {b['total_words']} | {b['valid_f0']} | {pct:.2f} |" if pct is not None else f"| [{b['lower_inclusive']}, {b['upper_exclusive']}) | 0 | 0 | unavailable |")
    lines += ["", "RMS/F0 quartile-group statistics, voiced support, full per-entry classifications, and provenance are in the JSON report and f0_coverage_entries.json. Missingness causes remain unresolved without listening.", "",
              f"Pause threshold: {pause['current_threshold_seconds']}. Current labels: {pause['current_pause_count']}. Global-gap candidates at the SAME threshold: {pause['counterfactual']['global_gap_candidates_all_timed_entries']}; with the current eligibility filter: {pause['counterfactual']['global_gap_candidates_with_production_eligibility']}.",
              f"There are {pause['segment_boundary_count']} boundaries; {pause['boundaries_with_positive_temporal_gap']} have positive gaps and {pause['boundary_gaps_above_existing_threshold']} exceed the threshold. Production first-word gaps omit these boundaries. This may explain sparse pauses; it does not prove that all temporal gaps are perceptually meaningful.", "",
              "Gap quantiles (including zeros):", "```json", json.dumps({k:pause[k] for k in ("within_segment","cross_segment","global_consecutive")},indent=2), "```", "",
              "RMS distribution and current/counterfactual bins:", "```json", json.dumps(rms,indent=2), "```", "",
              "Sample counts:", "```json", json.dumps(report["D_detection"],indent=2), "```", "",
              "Debug coverage and punctuation collisions:", "```json", json.dumps({k:report["E_visualization"][k] for k in ("debug_clip_coverage","punctuation_collisions")},ensure_ascii=False,indent=2), "```", "",
              "Recommendations (not implemented):"]
    lines += [f"- **{r['classification']}**: {r['finding']}" for r in report["F_recommendations"]]
    lines += ["", "No objective production software bug established. Word-level approximation, timing fallbacks, and estimator limitations require manual review. No syllable alignment or automatic tuning was implemented."]
    return "\n".join(lines)+"\n"


def generate(timeline_path, audio_path, debug_path, output, config_path):
    timeline_path, audio_path, output, config_path = [Path(p).resolve() for p in (timeline_path,audio_path,output,config_path)]
    debug_path=Path(debug_path).resolve() if debug_path else None
    full=json.loads(timeline_path.read_text(encoding="utf-8")); Timeline.from_dict(full)
    debug=json.loads(debug_path.read_text(encoding="utf-8")) if debug_path else None
    if debug: Timeline.from_dict(debug)
    if (timeline_path.parent/unquote(full["audio"]["src"])).resolve()!=audio_path or audio_path.name!=full["metadata"]["source_audio"]:
        raise ValueError("Audio must match the authoritative full timeline")
    protected=[timeline_path,audio_path,config_path,*([debug_path] if debug_path else []),
               *ROOT.glob("backend/*.py"),*ROOT.glob("config/*.yaml"),ROOT/"frontend/app.js",ROOT/"frontend/style.css"]
    if any(p.is_relative_to(output) for p in protected):
        raise ValueError("Validation output must not contain protected source/production files")
    before={str(p):sha256(p) for p in protected}
    config=ValidationConfig.load(config_path);result=analyze_timeline(full,debug,config);validate_events(result["events"],full)
    output.mkdir(parents=True,exist_ok=True)
    print(f"[Validation] Analyzed {len(result['f0_entries'])} entries; preparing {len(result['events'])} listening clips",flush=True)
    audio_report=write_event_clips(audio_path,output,result["events"],full["audio"]["duration"],config.context_seconds)
    after={str(p):sha256(p) for p in protected}
    if before!=after:raise RuntimeError("A protected source/production file changed during validation")
    dataset_id=hashlib.sha256((before[str(timeline_path)]+json.dumps(result["report"]["configuration"],sort_keys=True)).encode()).hexdigest()
    provenance={"source_timeline":timeline_path.name,"source_timeline_sha256":before[str(timeline_path)],
                "source_audio":audio_path.name,"source_audio_sha256":before[str(audio_path)],"dataset_id":dataset_id,
                "generated_at":datetime.now(timezone.utc).isoformat(),"protected_inputs_unchanged":True}
    report=result["report"];report.update(provenance);report["listening_audio"]=audio_report
    report["D_detection"]["total_sampled_events"]=len(result["events"])
    for name,data in result["packages"].items():write_json(output/(name+".json"),data)
    write_json(output/"validation_events.json",{**provenance,"events":result["events"]})
    write_json(output/"f0_coverage_entries.json",result["f0_entries"])
    write_json(output/"diagnostic_global_gaps.json",result["gap_entries"])
    write_json(output/"milestone_5_5_report.json",report)
    write_json(output/"validation_summary.json",{**provenance,"f0_valid":report["A_f0"]["valid_count"],"f0_missing":report["A_f0"]["missing_count"],
                                               "current_cues":report["D_detection"]["counts"],"sample_counts":report["D_detection"]["sample_counts"],"clips":audio_report,
                                               "main_report":"milestone_5_5_report.json","event_package":"validation_events.json"})
    (output/"README.md").write_text(review_readme(),encoding="utf-8")
    (output/"milestone_5_5_report.md").write_text(markdown_report(report),encoding="utf-8")
    print(f"[Validation] Saved {len(result['events'])} clips and reports; protected input hashes unchanged",flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeline",type=Path,default=ROOT/"data/processed/speech_full_timeline.json")
    parser.add_argument("--audio",type=Path,default=ROOT/"data/audio/speech_full.wav")
    parser.add_argument("--debug-timeline",type=Path,default=ROOT/"data/processed/speech_debug_timeline.json")
    parser.add_argument("--output",type=Path,default=ROOT/"data/validation")
    parser.add_argument("--config",type=Path,default=ROOT/"config/validation.yaml")
    args=parser.parse_args()
    try:generate(args.timeline,args.audio,args.debug_timeline,args.output,args.config)
    except Exception as error:
        print(f"Validation failed: {error}",file=sys.stderr);return 1
    return 0


if __name__=="__main__":sys.exit(main())
