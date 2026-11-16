"""Controlled pitch-only migration; transcript and non-pitch measurements are immutable."""
from copy import deepcopy
from dataclasses import asdict
import math
import numpy as np

from backend.audio_features import descriptive_statistics
from backend.ahn_mapping import map_visual, mapping_metadata
from backend.continuous_pitch import aggregate_pitch
from backend.schemas import AcousticFeatures, Timeline
from backend.speech_style import detect_word_styles, eligible_word, resolve_threshold
from backend.validation import flatten


def verify_authorization(result, review):
    if not result or result.get("review_version") != "milestone_5_7r" or result.get("dataset_id") != review.get("dataset_id"):
        raise ValueError("Missing/incompatible official Milestone 5.7R result")
    total = len(review["events"]); completed = result.get("completed",0)
    if result.get("recommendation") != "RECOMMEND_MIGRATION_TO_CONTINUOUS" or total == 0 or completed/total < review["config"]["minimum_completion"]:
        raise ValueError("Human validation does not authorize continuous migration")
    if result.get("selected_unique") != total or not math.isclose(result.get("completion_percentage",-1),100*completed/total):
        raise ValueError("Inconsistent review completion evidence")
    return {"recommendation":result["recommendation"],"completed":completed,"selected":total,"completion_percentage":result["completion_percentage"],"dataset_id":result["dataset_id"]}


def assert_pitch_only(old,new):
    """Compare all serialized fields after removing only explicitly mutable pitch fields."""
    a,b=deepcopy(old),deepcopy(new)
    for data in (a,b):
        data["normalization"].pop("pitch",None)
        data.pop("metadata",None) # Metadata audited explicitly below.
        for segment in data["segments"]:
            for word in segment["words"]:
                for key in ("f0_hz","voiced_fraction","frame_count","voiced_frame_count","status"):word["acoustic"].pop(key,None)
                word["style"].pop("emphasis",None)
                word["visual"].pop("color",None);word["visual"].pop("emphasis_marker",None)
    if a!=b: raise ValueError("An unrelated transcript/timing/RMS/label/weight/unit field drifted")
    for key in old["metadata"]:
        if key not in ("audio_features","speech_style_analysis","visual_mapping","production_pitch_mode","f0_migration","debug_clip") and old["metadata"][key]!=new["metadata"].get(key):
            raise ValueError(f"Unrelated metadata drift: {key}")
    for key in ("volume","punctuation"):
        if old["metadata"]["visual_mapping"][key]!=new["metadata"]["visual_mapping"][key]: raise ValueError("RMS bins or marker conventions drifted")
    return {"transcript":True,"STT":True,"timestamps":True,"duration":True,"derived":True,"RMS":True,"RMS_normalization":True,
            "font_weights":True,"extension_labels_markers":True,"global_gaps_overlap":True,"pause_labels_markers":True}


def migrate_full(full,track,style_config,mapping_config,provenance):
    """No audio decode, ASR, RMS, duration, extension or pause re-extraction."""
    data=deepcopy(full); timeline=Timeline.from_dict(data)
    if timeline.metadata.get("debug_clip"): raise ValueError("Migrate authoritative full audio before debug")
    if timeline.metadata["audio_features"]["mode"] != "isolated": raise ValueError("Pure migration requires an isolated baseline")
    words=[w for s in timeline.segments for w in s.words]
    lookup={w.id:w for w in words}
    for word in words:
        if word.timing_source=="segment_fallback":continue
        result=aggregate_pitch(track,word.start,word.end)
        word.acoustic=AcousticFeatures(word.acoustic.rms,result.f0_hz,result.voiced_fraction,result.frame_count,result.voiced_frame_count,result.status)
    eligible=[w for w in words if eligible_word(w)]
    pitches=[w.acoustic.f0_hz for w in eligible if w.acoustic.f0_hz is not None]
    timeline.normalization.pitch=descriptive_statistics(pitches)
    analysis=timeline.metadata["speech_style_analysis"]
    actual_strategies={k:asdict(v) for k,v in style_config.thresholds.items()}
    if actual_strategies!=analysis["strategies"]:raise ValueError("Detection strategy differs from accepted baseline")
    thresholds=analysis["thresholds"]
    old_p=thresholds["emphasis_pitch_hz"]
    new_p=resolve_threshold(pitches,style_config.thresholds["emphasis_pitch_hz"])
    volume=resolve_threshold([w.acoustic.rms for w in eligible],style_config.thresholds["emphasis_rms"])
    if volume!=thresholds["emphasis_rms"]:raise ValueError("RMS emphasis threshold changed")
    thresholds["emphasis_pitch_hz"]=new_p
    for word in words:
        detected=detect_word_styles(word,thresholds)
        if detected.extension!=word.style.extension or detected.pause_before!=word.style.pause_before:
            raise ValueError("Independent extension/pause labels changed")
        word.style.emphasis=detected.emphasis
        mapped=map_visual(word.acoustic,word.style,timeline.normalization,config=mapping_config)
        if mapped.font_weight!=word.visual.font_weight or mapped.extension_marker!=word.visual.extension_marker or mapped.pause_before_marker!=word.visual.pause_before_marker:
            raise ValueError("Non-pitch visual channel changed")
        word.visual=mapped
    analysis["distributions"]["emphasis_pitch_hz"]={"valid_count":len(pitches),"quantiles":{str(q):float(np.quantile(pitches,q,method="linear")) if pitches else None for q in style_config.diagnostic_quantiles}}
    count=sum(w.style.emphasis for w in eligible)
    analysis["counts"]["emphasis"]={"count":count,"percentage":count/len(eligible)*100 if eligible else 0}
    analysis["pitch_resolution_provenance"]={"mode":"continuous","strategy_unchanged":True,"migration":"5.8","cache_sha256":provenance["cache_sha256"]}
    timeline.metadata["visual_mapping"]=mapping_metadata(timeline,mapping_config)
    features=timeline.metadata["audio_features"]
    features.update(mode="continuous",continuous_track=deepcopy(track.metadata),
                    representative_f0="median reliable voiced frames from continuous full-audio track; frame centers in [start,end)",
                    voiced_fraction_definition="reliable voiced centers / all centers in the word interval",
                    pitch_timestamp_convention=track.metadata["timestamp_convention"],pitch_aggregation_rule=track.metadata["aggregation"],
                    pitch_padding_seconds=0,continuous_cache=deepcopy(provenance))
    timeline.metadata["production_pitch_mode"]="continuous"
    timeline.metadata["f0_migration"]={"milestone":"5.8",**provenance}
    data["normalization"]["pitch"]=asdict(timeline.normalization.pitch)
    data["metadata"]=timeline.metadata
    for segment in data["segments"]:
        for word in segment["words"]:
            updated=lookup[word["id"]]
            word["acoustic"]=asdict(updated.acoustic);word["style"]["emphasis"]=updated.style.emphasis
            word["visual"]["color"]=updated.visual.color;word["visual"]["emphasis_marker"]=updated.visual.emphasis_marker
    Timeline.from_dict(data)
    invariance=assert_pitch_only(full,data)
    original=flatten(full); updated=flatten(data)
    transitions=[];colors=[]
    def rgb(color):return np.array([int(color[i:i+2],16) for i in (1,3,5)])
    for before,after in zip(original,updated):
        transitions.append({"id":after["id"],"word":after["text"],"start":after["start"],"end":after["end"],
                            "old_F0":before["acoustic"]["f0_hz"],"new_F0":after["acoustic"]["f0_hz"],"old_P":old_p,"new_P":new_p,
                            "RMS":after["acoustic"]["rms"],"V":volume,"old_emphasis":before["style"]["emphasis"],"new_emphasis":after["style"]["emphasis"],
                            "reason":"unchanged pitch> P AND RMS>V rule with new F0 distribution and newly resolved P"})
        colors.append({"id":after["id"],"word":after["text"],"start":after["start"],"end":after["end"],"old_F0":before["acoustic"]["f0_hz"],"new_F0":after["acoustic"]["f0_hz"],
                       "old_color":before["visual"]["color"],"new_color":after["visual"]["color"],"RGB_distance":float(np.linalg.norm(rgb(before["visual"]["color"])-rgb(after["visual"]["color"])))})
    added=[r for r in transitions if not r["old_emphasis"] and r["new_emphasis"]]
    removed=[r for r in transitions if r["old_emphasis"] and not r["new_emphasis"]]
    gained=[r for r in colors if r["old_F0"] is None and r["new_F0"] is not None]
    lost=[r for r in colors if r["old_F0"] is not None and r["new_F0"] is None]
    valid=[r for r in colors if r["new_F0"] is not None]
    examples={"newly_colored":gained[:3],"lost_to_white":lost,"largest_change":sorted(colors,key=lambda r:(-r["RGB_distance"],r["id"]))[:3],
              "near_median":sorted(valid,key=lambda r:(abs(r["new_F0"]-timeline.normalization.pitch.median),r["id"]))[:3],
              "low":min(valid,key=lambda r:r["new_F0"]) if valid else None,"high":max(valid,key=lambda r:r["new_F0"]) if valid else None}
    report={"old_mode":"isolated","new_mode":"continuous","old_pitch":full["normalization"]["pitch"],"new_pitch":data["normalization"]["pitch"],
            "total_words":len(words),"valid_added":len(gained),"valid_lost":len(lost),"net_valid_increase":len(gained)-len(lost),
            "old_P":old_p,"new_P":new_p,"P_change":new_p-old_p,"P_change_percentage":(new_p-old_p)/old_p*100 if old_p else None,"V":volume,
            "old_emphasis_count":sum(r["old_emphasis"] for r in transitions),"new_emphasis_count":count,"added_emphasis":added,"removed_emphasis":removed,
            "unchanged_positive_emphasis":[r for r in transitions if r["old_emphasis"] and r["new_emphasis"]],
            "colors_identical":sum(r["old_color"]==r["new_color"] for r in colors),"colors_changed":sum(r["old_color"]!=r["new_color"] for r in colors),
            "null_to_valid":len(gained),"null_to_colored":sum(r["new_color"]!="#FFFFFF" for r in gained),"valid_to_null_white":len(lost),
            "color_examples":examples,"color_entries":colors,"invariance":invariance}
    return data,report


def inherit_debug(debug,full):
    data=deepcopy(debug);lookup={w["id"]:w for s in full["segments"] for w in s["words"]}
    for segment in data["segments"]:
        for word in segment["words"]:
            source=lookup[word["id"]]
            for key in ("acoustic","style","visual"):word[key]=deepcopy(source[key])
    data["normalization"]=deepcopy(full["normalization"])
    for key in ("audio_features","speech_style_analysis","visual_mapping","production_pitch_mode","f0_migration"):
        data["metadata"][key]=deepcopy(full["metadata"][key])
    Timeline.from_dict(data);assert_pitch_only(debug,data)
    return data
