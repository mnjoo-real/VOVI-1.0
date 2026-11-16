"""Deterministic researcher listening tasks and conservative, read-only decisions."""
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

from backend.validation import flatten, spaced_sample

QUESTIONS = {
    "continuous_only_f0": {
        "f0_plausibility": ["plausible", "questionable", "clearly_implausible", "cannot_judge"],
        "clearly_voiced": ["yes", "no", "unsure"]},
    "f0_disagreement": {"estimate_preference": ["estimate_a", "estimate_b", "both_plausible", "neither_plausible", "cannot_judge"]},
    "new_pause": {"pause_character": ["clearly_meaningful", "noticeable_unclear", "ordinary_spacing", "not_perceptible", "cannot_judge"],
                  "ellipsis_justified": ["yes", "maybe", "no", "cannot_judge"]},
    "weight_900": {"rms_source": ["loud_speech", "speech_plus_applause", "speech_plus_background", "non_speech_dominant", "transient_noise", "unclear"],
                   "weight_defensible": ["yes", "maybe", "no", "cannot_judge"]},
    "emphasis": {"emphasis": ["clearly_emphasized", "possibly_emphasized", "not_emphasized", "cannot_judge"]},
    "extension": {"extension": ["clearly_elongated", "possibly_elongated", "not_elongated", "cannot_judge"]},
}

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()

def select_review(full, comparison, pause_report, config):
    rows = flatten(full); lookup = {r["id"]:r for r in rows}
    pitches = {r["id"]:r for r in comparison["entries"]}
    gaps = {r["id"]:r for r in pause_report["entries"]}
    selected = {}; sampling = {}
    def add(category, candidates, count, method):
        candidates = list(candidates)[:count]
        sampling[category] = {"requested":count,"selected":len(candidates),"method":method,"ids":[r["id"] for r in candidates]}
        for row in candidates: selected.setdefault(row["id"],[]).append(category)
    # Full weight-900 population first; overlap preference saves repeated listening.
    weight = sorted([r for r in rows if r["visual"]["font_weight"] == 900],key=lambda r:(r["start"],r["id"]))
    add("weight_900",weight,len(weight),"all production weight-900 entries; no exclusion")
    gained = [r for r in comparison["entries"] if r["availability"] == "continuous_only"]
    gain_selection = []; gain_bins = []
    edges = config["duration_edges"]
    for left,right in zip(edges,edges[1:]):
        candidates = [r for r in gained if left <= r["duration"] < (right if right is not None else math.inf)]
        # Include one sparse example per bin when available; prefer 2+ otherwise.
        sparse = sorted([r for r in candidates if r["continuous"]["voiced_frame_count"] == 1],key=lambda r:(r["start"],r["id"]))
        supported = sorted([r for r in candidates if r["continuous"]["voiced_frame_count"] > 1],key=lambda r:(r["id"] not in selected,r["start"],r["id"]))
        chosen = supported[:2] + sparse[:1]
        chosen_ids = {r["id"] for r in chosen}
        chosen += [r for r in supported+sparse if r["id"] not in chosen_ids][:max(0,config["duration_bin_quota"]-len(chosen))]
        gain_selection += chosen
        gain_bins.append({"lower":left,"upper":right,"available":len(candidates),"selected":len(chosen),"sparse_selected":sum(r["continuous"]["voiced_frame_count"] == 1 for r in chosen)})
    target = config["counts"]["continuous_only_f0"]
    chosen_ids = {r["id"] for r in gain_selection}
    gain_selection += sorted([r for r in gained if r["id"] not in chosen_ids],key=lambda r:(-r["continuous"]["voiced_frame_count"],r["start"],r["id"]))[:max(0,target-len(gain_selection))]
    add("continuous_only_f0",gain_selection,target,"duration quotas; 2 supported + 1 sparse if available; deterministic redistribution")
    sampling["continuous_only_f0"]["bins"] = gain_bins
    both = [r for r in comparison["entries"] if r["availability"] == "both_valid"]
    absolute = sorted(both,key=lambda r:(-r["absolute_difference_hz"],r["start"],r["id"]))
    relative = sorted(both,key=lambda r:(-r["relative_difference_percent"],r["start"],r["id"]))
    disagreement = []; seen = set()
    for a,b in zip(absolute,relative):
        for row in (a,b):
            if row["id"] not in seen: disagreement.append(row); seen.add(row["id"])
    add("f0_disagreement",disagreement,config["counts"]["f0_disagreement"],"interleave largest absolute and relative differences; unique canonical events")
    pause_rows = [r for r in pause_report["newly_detected_events"] if r["segment_boundary"]]
    pause_selection = []; pause_bins = []
    edges = config["pause_edges"]
    for left,right in zip(edges,edges[1:]):
        candidates = [r for r in pause_rows if left <= r["new_gap"] < (right if right is not None else math.inf)]
        chosen = spaced_sample(candidates,config["pause_bin_quota"],key=lambda r:(r["new_gap"],r["start"],r["id"]))
        pause_selection += chosen
        pause_bins.append({"lower":left,"upper":right,"available":len(candidates),"selected":len(chosen)})
    target = config["counts"]["new_pause"]; seen = {r["id"] for r in pause_selection}
    pause_selection += spaced_sample([r for r in pause_rows if r["id"] not in seen],max(0,target-len(pause_selection)))
    add("new_pause",pause_selection,target,"4 near / 4 medium / 4 large; spaced stable sampling and transparent redistribution")
    sampling["new_pause"]["bins"] = pause_bins
    thresholds = full["metadata"]["speech_style_analysis"]["thresholds"]
    for category in ("emphasis","extension"):
        positives = [r for r in rows if r["style"][category]]
        if category == "emphasis":
            score = lambda r: min(r["acoustic"]["f0_hz"]/thresholds["emphasis_pitch_hz"],r["acoustic"]["rms"]/thresholds["emphasis_rms"])
        else: score = lambda r: r["derived"]["duration_per_syllable"]/thresholds["extension_duration_per_syllable"]
        ranked = sorted(positives,key=lambda r:(score(r),r["start"],r["id"]))
        candidates = [r for r in ranked if r["id"] in selected][:3]
        for pool in (ranked, list(reversed(ranked)),sorted(positives,key=lambda r:(r["duration"],r["id"])),
                     sorted(positives,key=lambda r:(r["acoustic"]["rms"],r["id"])),sorted(positives,key=lambda r:((r.get("derived") or {}).get("korean_syllable_count",0),r["id"]))):
            if len(candidates) >= config["counts"][category]: break
            seen = {r["id"] for r in candidates}
            candidates += [r for r in spaced_sample(pool,4) if r["id"] not in seen][:min(2,config["counts"][category]-len(candidates))]
        seen = {r["id"] for r in candidates}
        candidates += [r for r in ranked if r["id"] not in seen][:max(0,config["counts"][category]-len(candidates))]
        add(category,candidates,config["counts"][category],"overlap reuse, near/strong positives, duration, RMS and syllable-count diversity")
    chronological = sorted(rows,key=lambda r:(r["start"],r["end"],r["id"]))
    neighbors = {r["id"]:(chronological[i-1] if i else None,chronological[i+1] if i+1<len(rows) else None) for i,r in enumerate(chronological)}
    segment_text = {s["id"]:s["text"] for s in full["segments"]}
    events = []
    for identifier,categories in selected.items():
        row = lookup[identifier]; pitch = pitches[identifier]; previous,next_word = neighbors[identifier]
        order = ["legacy","continuous"] if int(digest(identifier)[0],16)%2 == 0 else ["continuous","legacy"]
        neighbor = lambda r: {k:r[k] for k in ("id","text","start","end")} if r else None
        events.append({"event_id":"review_5_7_"+identifier,"canonical_id":identifier,"canonical_word_id":identifier,"categories":sorted(categories),
                       "word":row["text"],"segment_text":segment_text[row["segment_id"]],"start":row["start"],"end":row["end"],
                       "previous_word":neighbor(previous),"next_word":neighbor(next_word),"duration":row["duration"],"gap_before":row["pause_before"],
                       "legacy_f0_hz":pitch["legacy"]["f0_hz"],"continuous_f0_hz":pitch["continuous"]["f0_hz"],
                       "legacy_voiced_support":pitch["legacy"],"continuous_voiced_support":pitch["continuous"],
                       "rms":row["acoustic"]["rms"],"font_weight":row["visual"]["font_weight"],"extension":row["style"]["extension"],
                       "emphasis":row["style"]["emphasis"],"pause_before":row["style"]["pause_before"],"visual":row["visual"],
                       "derived":row["derived"],"thresholds":thresholds,"pause_comparison":gaps[identifier],"estimate_order":order,
                       "notes_for_review":"Researcher acoustic sanity check; categories may overlap. Judge every applicable question once.",
                       "focus_start":min(row["start"],previous["end"]) if "new_pause" in categories and previous else row["start"],"focus_end":row["end"]})
    events.sort(key=lambda e:(e["start"],e["end"],e["canonical_id"]))
    return {"review_version":"5.7","reviewer":None,"scope":"researcher listening sanity validation; not a DHH study or accessibility evaluation",
            "config":deepcopy(config),"questions":QUESTIONS,"sampling":sampling,"unique_event_count":len(events),
            "category_counts":dict(Counter(c for e in events for c in e["categories"])),"events":events,
            "count_note":"Category quotas total 63 before deduplication; slightly outside 50-60 is reported rather than dropping required category coverage."}

def validate_annotations(review, export):
    if export.get("review_version") != "5.7" or export.get("dataset_id") != review["dataset_id"]:
        raise ValueError("Annotation version/dataset fingerprint mismatch")
    if "source_timeline_sha256" in export and export["source_timeline_sha256"] != review["source_timeline_sha256"]:
        raise ValueError("Annotation source fingerprint mismatch")
    if not isinstance(export.get("events"),list): raise ValueError("Annotation events must be a list")
    lookup = {e["event_id"]:e for e in review["events"]}; seen = set(); annotations = []
    for annotation in export["events"]:
        identifier = annotation.get("event_id")
        if identifier not in lookup or identifier in seen: raise ValueError("Unknown or duplicate annotation event ID")
        seen.add(identifier); event = lookup[identifier]
        if annotation.get("categories") != event["categories"] or annotation.get("canonical_id") != event["canonical_id"]:
            raise ValueError("Annotation canonical/category mismatch")
        judgments = annotation.get("judgments")
        if not isinstance(judgments,dict): raise ValueError("Judgments must be a mapping")
        allowed = {key:options for category in event["categories"] for key,options in review.get("questions",QUESTIONS)[category].items()}
        if any(key not in allowed or value not in allowed[key] for key,value in judgments.items()):
            raise ValueError("Invalid category/judgment combination")
        if not isinstance(annotation.get("note",""),str): raise ValueError("Note must be text")
        if annotation.get("estimate_order") != event["estimate_order"]: raise ValueError("Estimate A/B provenance mismatch")
        if "submitted" in annotation and type(annotation["submitted"]) is not bool: raise ValueError("Submitted flag must be boolean")
        annotations.append({**deepcopy(annotation),"complete":set(judgments)==set(allowed) and annotation.get("submitted",True)})
    return annotations

def analyze_human(review, export=None):
    annotations = validate_annotations(review,export) if export is not None else []
    lookup = {e["event_id"]:e for e in review["events"]}
    complete = [a for a in annotations if a["complete"]]
    completion = len(complete)/len(review["events"]) if review["events"] else 0
    def counts(category,key):
        return {option:sum(category in lookup[a["event_id"]]["categories"] and a["judgments"].get(key)==option for a in annotations) for option in QUESTIONS[category][key]}
    f0 = counts("continuous_only_f0","f0_plausibility"); judgeable = sum(f0[k] for k in ("plausible","questionable","clearly_implausible"))
    ratio = lambda numerator,denominator: numerator/denominator if denominator else None
    preference = Counter({k:0 for k in ("continuous_preferred","legacy_preferred","both_plausible","neither_plausible","cannot_judge")})
    for a in annotations:
        if "f0_disagreement" not in lookup[a["event_id"]]["categories"]: continue
        choice = a["judgments"].get("estimate_preference")
        if choice in ("estimate_a","estimate_b"):
            method = lookup[a["event_id"]]["estimate_order"][0 if choice == "estimate_a" else 1]
            preference[method+"_preferred"] += 1
        elif choice: preference[choice] += 1
    config = review["config"]; technical = review["technical_criteria"]
    technical_pass = all(value is True for key,value in technical.items() if key != "human_listening")
    direct_judgeable = sum(preference[k] for k in ("continuous_preferred","legacy_preferred","both_plausible","neither_plausible"))
    minimum = config["minimum_judgeable_f0_per_group"]
    enough = judgeable >= minimum and direct_judgeable >= minimum
    human_pass = enough and ratio(f0["plausible"]+f0["questionable"],judgeable) >= config["acceptable_continuous_only_rate"] and ratio(f0["clearly_implausible"],judgeable) <= config["maximum_clearly_implausible_rate"] and preference["continuous_preferred"]+preference["both_plausible"] >= preference["legacy_preferred"] and preference["neither_plausible"] <= preference["continuous_preferred"]+preference["both_plausible"]
    if export is None or not annotations: status = "HUMAN REVIEW NOT COMPLETED"
    elif completion < config["minimum_completion"]: status = "INSUFFICIENT HUMAN VALIDATION"
    else: status = "HUMAN REVIEW COMPLETION REQUIREMENT MET"
    recommendation = "MORE_VALIDATION_REQUIRED" if completion < config["minimum_completion"] or not enough else "RECOMMEND_MIGRATION_TO_CONTINUOUS" if technical_pass and human_pass else "KEEP_ISOLATED"
    emph = counts("emphasis","emphasis"); extension = counts("extension","extension")
    first_minute = []
    for event in review["events"]:
        if "weight_900" in event["categories"] and event["start"] < 60:
            annotation = next((a for a in annotations if a["event_id"] == event["event_id"]),None)
            source = annotation["judgments"].get("rms_source") if annotation else None
            first_minute.append({"canonical_id":event["canonical_id"],"start":event["start"],"judgments":annotation["judgments"] if annotation else None,
                                 "applause_assessment":"confirmed by researcher response" if source == "speech_plus_applause" else "unresolved" if source in (None,"unclear","non_speech_dominant") else "not explicitly reported in this response"})
    rms = counts("weight_900","rms_source")
    contamination = "observed in some reviewed events" if rms["speech_plus_applause"] else "unresolved" if sum(rms.values()) == 0 or rms["unclear"] or rms["non_speech_dominant"] else "not observed in reviewed responses; not evidence of absence in recording"
    return {"review_version":"5.7","dataset_id":review["dataset_id"],"status":status,"selected_unique":len(review["events"]),"completed":len(complete),
            "completion_percentage":completion*100,"partial_events":sum(not a["complete"] for a in annotations),
            "review_mode_counts":dict(Counter(a.get("review_mode","unspecified") for a in complete)),
            "automatic_values_seen_before_submission_count":sum(bool(a.get("automatic_values_seen_before_submission")) for a in complete),
            "recommendation":recommendation,"production_changed":False,"production_mode":"isolated","technical_coverage":review["technical_coverage"],
            "technical_criteria_satisfied":technical_pass,"continuous_only":{"counts":f0,"judgeable":judgeable,"plausible_rate":ratio(f0["plausible"],judgeable),"acceptable_rate":ratio(f0["plausible"]+f0["questionable"],judgeable),"clearly_implausible_rate":ratio(f0["clearly_implausible"],judgeable),"voiced_speech":counts("continuous_only_f0","clearly_voiced")},
            "disagreement_preference":dict(preference),"judgeable_f0_sufficiency":enough,
            "pause":{"character":counts("new_pause","pause_character"),"ellipsis":counts("new_pause","ellipsis_justified"),"global_measurement":"structurally correct; retain global adjacency regardless of semantic judgments","threshold_review":"later review may be warranted; no tuning performed"},
            "RMS":{"sources":rms,"weight_defensible":counts("weight_900","weight_defensible"),"first_minute_events":first_minute,"applause_status":contamination,
                   "recommendation":"FUTURE_NON_SPEECH_FILTERING_RECOMMENDED" if rms["speech_plus_applause"]+rms["non_speech_dominant"]+rms["transient_noise"] else "NO_CHANGE","mapping":"retain current min/max; never automatically exclude samples"},
            "emphasis":{"counts":emph,"broad_positive_rate":ratio(emph["clearly_emphasized"]+emph["possibly_emphasized"],sum(emph.values())-emph["cannot_judge"])},
            "extension":{"counts":extension,"broad_positive_rate":ratio(extension["clearly_elongated"]+extension["possibly_elongated"],sum(extension.values())-extension["cannot_judge"]),"limitation":"word duration-per-syllable proxy cannot localize elongated syllables"},
            "observations_with_notes":[{"event_id":a["event_id"],"note":a.get("note","")} for a in annotations if a.get("note")],
            "conclusions":[{"type":"TECHNICAL FINDING","text":"5.6 coverage/structural diagnostics retained; no production change"},
                           {"type":"HUMAN LISTENING OBSERVATION","text":status+"; counts describe supplied judgments only"},
                           {"type":"PROJECT DECISION RULE","text":recommendation+"; completion >=90%, judgeable minimum 3 per F0 group, acceptable >=80%, clearly implausible <=20%, continuous+both >=legacy and neither <=continuous+both; explicit approval still required"}],
            "next_step":"B: seek explicit continuous migration approval before Milestone 6" if recommendation == "RECOMMEND_MIGRATION_TO_CONTINUOUS" else "A: isolated remains production; researcher may choose Milestone 6 separately" if recommendation == "KEEP_ISOLATED" else "C: perform remaining or additional targeted listening validation",
            "annotations":annotations}

def results_markdown(result):
    lines = ["# Milestone 5.7 researcher listening decision support", "",result["status"],
             f"Selected {result['selected_unique']}; completed {result['completed']} ({result['completion_percentage']:.2f}%). Recommendation: {result['recommendation']}.",
             "Production remains isolated; no migration, threshold tuning, mapping change or Milestone 6 work occurred."]
    for title,key in [("1. Review completion","status"),("2. Continuous F0","continuous_only"),("Direct disagreement preference","disagreement_preference"),("Technical coverage","technical_coverage"),("3. Pause","pause"),("4. RMS / applause","RMS"),("5. Emphasis","emphasis"),("6. Extension","extension"),("7. Next step","next_step"),("Conclusion types","conclusions"),("Researcher notes (failure patterns require manual interpretation)","observations_with_notes")]:
        lines += ["",title,"```json",json.dumps(result[key],ensure_ascii=False,indent=2),"```"]
    return "\n".join(lines)+"\n"
