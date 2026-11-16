"""Milestone 5.6 timing correction and diagnostic comparisons; no ASR or RMS extraction."""
from copy import deepcopy
from dataclasses import asdict
import math
import numpy as np
from backend.schemas import Timeline
from backend.speech_style import detect_pause
from backend.timing import apply_global_gaps
from backend.validation import flatten, eligible, number, percentage, quantiles, valid_f0
from backend.continuous_pitch import aggregate_pitch


def correct_timing(full):
    """Preserve serialized fields; change gaps, pause labels/markers and their provenance only."""
    result = deepcopy(full)
    timeline = Timeline.from_dict(result)
    measurements = apply_global_gaps(timeline)
    rows = flatten(full); lookup = {r["id"]: r for r in rows}
    threshold = full["metadata"]["speech_style_analysis"]["thresholds"]["pause_gap_seconds"]
    marker = full["metadata"]["visual_mapping"]["punctuation"]["pause_before"]
    comparisons = []
    for segment in result["segments"]:
        for word in segment["words"]:
            old = lookup[word["id"]]; measurement = measurements[word["id"]]
            word["pause_before"] = measurement["gap_before"]
            word["overlap_before"] = measurement["overlap_before"]
            label = eligible(old) and detect_pause(word["pause_before"], threshold)
            word["style"]["pause_before"] = label
            word["visual"]["pause_before_marker"] = marker if label else None
            previous = lookup.get(measurement["previous_id"]); next_word = lookup.get(measurement["next_id"])
            neighbor = lambda row: {k: row[k] for k in ("id", "text", "start", "end", "segment_id", "timing_source")} if row else None
            comparisons.append({"id": word["id"], "word": word["text"], "start": word["start"], "end": word["end"],
                                "old_gap": old.get("pause_before"), "new_gap": word["pause_before"],
                                "old_label": old["style"]["pause_before"], "new_label": label,
                                "eligible": eligible(old), "threshold_seconds": threshold,
                                "candidate_above_threshold": detect_pause(word["pause_before"], threshold),
                                "previous_word": neighbor(previous), "next_word": neighbor(next_word), **measurement})
    result["metadata"]["timing"] = timeline.metadata["timing"]
    result["metadata"]["audio_features"].setdefault("mode", "isolated")
    analysis = result["metadata"]["speech_style_analysis"]
    analysis["legacy_gap_population"] = analysis["gap_population"]
    analysis["gap_population"] = "strictly positive eligible global chronological gaps"
    analysis["pause_threshold_provenance"] = {"milestone": "5.6", "value_retained_from": "accepted segment-local M4/M5 full analysis", "retuned": False}
    analysis["legacy_pause_distribution"] = deepcopy(analysis["distributions"]["pause_gap_seconds"])
    positive = [r["new_gap"] for r in comparisons if r["eligible"] and number(r["new_gap"]) and r["new_gap"] > 0]
    analysis["distributions"]["pause_gap_seconds"] = {"valid_count": len(positive), "quantiles": quantiles(positive)["quantiles"], "used_to_resolve_threshold": False}
    new_count = sum(r["new_label"] for r in comparisons)
    analysis["counts"]["pause_before"] = {"count": new_count, "percentage": percentage(new_count, analysis["total_analyzed_words"])}
    gaps = [r["new_gap"] for r in comparisons if r["eligible"] and number(r["new_gap"])]
    result["normalization"]["gap"] = {"min": min(gaps), "median": float(np.median(gaps)), "max": max(gaps), "valid_count": len(gaps)} if gaps else None
    Timeline.from_dict(result)
    added = [r for r in comparisons if r["new_label"] and not r["old_label"]]
    removed = [r for r in comparisons if r["old_label"] and not r["new_label"]]
    report = {"old_semantics": "segment_words: first word 0; later max(0, original start - previous corrected end); segment fallback null",
              "new_semantics": result["metadata"]["timing"], "D_space": threshold, "threshold_unchanged": True,
              "old_pause_count": sum(r["old_label"] for r in comparisons), "new_pause_count": new_count,
              "unchanged_positive_events": [r for r in comparisons if r["new_label"] and r["old_label"]],
              "unchanged_label_count": sum(r["old_label"] == r["new_label"] for r in comparisons),
              "newly_detected_events": added, "removed_events": removed,
              "new_cross_segment_pause_count": sum(r["segment_boundary"] for r in added),
              "new_candidates_above_threshold": sum(r["candidate_above_threshold"] for r in comparisons),
              "new_eligible_candidates": sum(r["candidate_above_threshold"] and r["eligible"] for r in comparisons),
              "new_final_labels": new_count, "entries": comparisons,
              "interpretation": "Temporal measurement correction; perceptual meaningfulness still requires listening"}
    return result, report


def compare_pitch(full, track, criteria):
    entries = []
    for row in flatten(full):
        legacy = deepcopy(row["acoustic"])
        if row.get("timing_source") == "segment_fallback":
            continuous = {"f0_hz": None, "voiced_fraction": 0, "frame_count": 0, "voiced_frame_count": 0, "status": "segment_fallback"}
        else:
            continuous = asdict(aggregate_pitch(track, row["start"], row["end"]))
        continuous["rms"] = legacy["rms"]
        lv, cv = valid_f0({"acoustic": legacy}), valid_f0({"acoustic": continuous})
        delta = abs(legacy["f0_hz"] - continuous["f0_hz"]) if lv and cv else None
        entries.append({"id": row["id"], "word": row["text"], "start": row["start"], "end": row["end"],
                        "duration": row["duration"], "rms": legacy["rms"], "legacy": legacy, "continuous": continuous,
                        "legacy_valid": lv, "continuous_valid": cv,
                        "absolute_difference_hz": delta, "relative_difference_percent": delta / legacy["f0_hz"]*100 if delta is not None else None,
                        "availability": "both_valid" if lv and cv else "legacy_only" if lv else "continuous_only" if cv else "neither"})
    def group(selected):
        lv = sum(r["legacy_valid"] for r in selected); cv = sum(r["continuous_valid"] for r in selected)
        return {"total": len(selected), "legacy_valid": lv, "continuous_valid": cv,
                "legacy_percentage": percentage(lv, len(selected)), "continuous_percentage": percentage(cv, len(selected)),
                "improvement_percentage_points": percentage(cv-lv, len(selected))}
    edges = [0, .1, .2, .3, .5, 1, math.inf]
    durations = [{"lower_inclusive": a, "upper_exclusive": b if math.isfinite(b) else None,
                  **group([r for r in entries if a <= r["duration"] < b])} for a,b in zip(edges, edges[1:])]
    rms = [r["rms"] for r in entries if number(r["rms"])]
    rms_edges = np.quantile(rms, [.25, .5, .75]).tolist() if rms else []
    rms_bins = [{"quartile": i+1, **group([r for r in entries if number(r["rms"]) and np.searchsorted(rms_edges,r["rms"],side="right") == i])} for i in range(4)]
    rms_bins.append({"quartile": "missing_RMS", **group([r for r in entries if r["rms"] is None])})
    support = {mode: {str(n): sum(r[mode+"_valid"] and (r[mode]["voiced_frame_count"] == n if n < 3 else r[mode]["voiced_frame_count"] >= 3) for r in entries) for n in (1,2,3)} for mode in ("legacy", "continuous")}
    def quality(mode):
        valid = [r for r in sorted(entries,key=lambda r:(r["start"],r["end"],r["id"])) if r[mode+"_valid"]]
        margin = criteria["boundary_margin_relative"]
        boundary = [r for r in valid if r[mode]["f0_hz"] <= track.metadata["fmin_hz"]*(1+margin) or r[mode]["f0_hz"] >= track.metadata["fmax_hz"]*(1-margin)]
        jumps = [{"previous_id": a["id"], "id": b["id"], "semitones": abs(12*math.log2(b[mode]["f0_hz"]/a[mode]["f0_hz"]))} for a,b in zip(valid,valid[1:])]
        jumps = [j for j in jumps if j["semitones"] > criteria["implausible_jump_semitones"]]
        low = float(np.quantile(rms,.25)) if rms else 0
        return {"boundary_count": len(boundary), "boundary_percentage_valid": percentage(len(boundary),len(valid)), "boundary_ids": [r["id"] for r in boundary],
                "large_jump_count": len(jumps), "large_jump_percentage_pairs": percentage(len(jumps),max(0,len(valid)-1)), "jump_events": jumps,
                "low_RMS_valid_count": sum(r["rms"] is not None and r["rms"] <= low for r in valid), "zero_RMS_valid_count": sum(r["rms"] == 0 for r in valid),
                "interpretation": "Diagnostic flags, not semantic errors; jumps measured between successive available word estimates, including intervening missing words"}
    report = {"summary": group(entries), "availability_counts": {k: sum(r["availability"] == k for r in entries) for k in ("both_valid","legacy_only","continuous_only","neither")},
              "duration_bins": durations, "rms_quartile_edges": rms_edges, "rms_bins": rms_bins,
              "voiced_support": support, "absolute_difference_hz": quantiles((r["absolute_difference_hz"] for r in entries),(.5,.9)),
              "voiced_support_labels": {"1":"one frame", "2":"two frames", "3":"three or more frames"},
              "relative_difference_percent": quantiles((r["relative_difference_percent"] for r in entries),(.5,.9)),
              "relative_difference_denominator": "legacy F0", "quality": {m: quality(m) for m in ("legacy","continuous")},
              "track_metadata": track.metadata, "entries": entries}
    return report


def rms_audit(full):
    segments = {s["id"]: s["text"] for s in full["segments"]}
    measured = sorted((r for r in flatten(full) if number(r["acoustic"]["rms"])), key=lambda r:(-r["acoustic"]["rms"],r["start"],r["id"]))
    def details(row):
        return {"id": row["id"], "word": row["text"], "start": row["start"], "end": row["end"], "rms": row["acoustic"]["rms"],
                "font_weight": row["visual"]["font_weight"], "f0_hz": row["acoustic"]["f0_hz"], "segment_text": segments[row["segment_id"]],
                "recording_relative_seconds": row["start"], "intersects_first_60_seconds": row["start"] < 60 and row["end"] > 0,
                "applause_overlap": "unknown; no supplied manual applause boundaries"}
    top = [details(r) for r in measured[:30]]
    weights = [details(r) for r in measured if r["visual"]["font_weight"] == 900]
    return {"top_30": top, "weight_900_events": weights, "maximum": top[0] if top else None,
            "top_30_first_60_count": sum(r["intersects_first_60_seconds"] for r in top),
            "weight_900_first_60_count": sum(r["intersects_first_60_seconds"] for r in weights),
            "maximum_in_first_60": top[0]["intersects_first_60_seconds"] if top else None,
            "contamination_status": "unresolved; requires manual listening; metadata alone does not establish non-speech energy",
            "applause_boundaries": None, "RMS_mapping_changed": False, "audio_removed_or_denoised": False}
