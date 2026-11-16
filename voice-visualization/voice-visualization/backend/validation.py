"""Read-only diagnostics over stored analysis. No extraction, tuning, or mapping."""
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ValidationConfig:
    context_seconds: float
    examples_per_group: int
    extension_examples: int
    duration_edges_seconds: list
    very_short_seconds: float
    low_rms_quantile: float
    moderate_rms_quantile: float
    low_voiced_fraction: float
    near_zero_voiced_fraction: float
    near_one_voiced_fraction: float
    gap_tolerance_seconds: float

    def __post_init__(self):
        if not number(self.context_seconds) or self.context_seconds < 0:
            raise ValueError("Context must be finite and nonnegative")
        if any(type(v) is not int or v <= 0 for v in (self.examples_per_group, self.extension_examples)):
            raise ValueError("Sample counts must be positive integers")
        if not self.duration_edges_seconds or any(not number(v) or v <= 0 for v in self.duration_edges_seconds) or sorted(set(self.duration_edges_seconds)) != self.duration_edges_seconds:
            raise ValueError("Duration edges must be positive and strictly increasing")
        if not number(self.very_short_seconds) or self.very_short_seconds <= 0 or not number(self.gap_tolerance_seconds) or self.gap_tolerance_seconds < 0:
            raise ValueError("Diagnostic duration/tolerance must be finite and valid")
        for name in ("low_rms_quantile", "moderate_rms_quantile", "low_voiced_fraction", "near_zero_voiced_fraction", "near_one_voiced_fraction"):
            if not number(getattr(self, name)) or not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")

    @classmethod
    def load(cls, path):
        import yaml
        return cls(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def percentage(count, total):
    return count / total * 100 if total else None


def quantiles(values, levels=(0, .25, .5, .75, .9, .95, .99, 1)):
    values = [v for v in values if number(v)]
    return {"count": len(values), "method": "linear", "quantiles": {
        str(q): float(np.quantile(values, q, method="linear")) if values else None for q in levels}}


def median(values):
    return quantiles(values, (.5,))["quantiles"]["0.5"]


def flatten(timeline):
    """Copy the actual serialized fields, retaining the canonical IDs and provenance."""
    return [{**deepcopy(w), "segment_id": s["id"], "segment_word_index": i}
            for s in timeline["segments"] for i, w in enumerate(s["words"])]


def valid_f0(row):
    a = row.get("acoustic") or {}
    return number(a.get("f0_hz")) and a["f0_hz"] > 0 and a.get("voiced_frame_count", 0) > 0


def eligible(row):
    a = row.get("acoustic") or {}
    return (row.get("timing_source", "word") == "word" and number(row.get("duration")) and row["duration"] > 0
            and number(a.get("rms")) and a["rms"] >= 0 and a.get("status") not in ("invalid_interval", "segment_fallback"))


def chronological_gaps(rows, tolerance=1e-6):
    """Signed gaps are evidence; substantial overlap is not interpreted as silence.

    Missing/invalid timestamps are excluded from ordering and reported separately.
    Adjacency among remaining rows is explicitly adjacency of valid timed entries.
    """
    timed, invalid = [], []
    for row in rows:
        start, end = row.get("start"), row.get("end")
        if number(start) and number(end) and 0 <= start <= end:
            timed.append(row)
        else:
            invalid.append({"word_id": row.get("id"), "diagnostic_global_gap_before": None, "reason": "missing_or_invalid_timestamps"})
    timed.sort(key=lambda r: (r["start"], r["end"], str(r.get("id", ""))))
    result = []
    previous = None
    for row in timed:
        signed = row["start"] - previous["end"] if previous else None
        overlap = signed is not None and signed < -tolerance
        gap = None if signed is None or overlap else max(0.0, signed)
        result.append({"word_id": row["id"], "word": row.get("text"), "segment_id": row.get("segment_id"),
                       "previous_word_id": previous["id"] if previous else None,
                       "previous_word": previous.get("text") if previous else None,
                       "previous_end": previous["end"] if previous else None,
                       "next_start": row["start"], "stored_gap_before": row.get("pause_before"),
                       "signed_temporal_gap": signed, "diagnostic_global_gap_before": gap,
                       "segment_boundary": bool(previous and row.get("segment_id") != previous.get("segment_id")),
                       "current_pause_label": bool((row.get("style") or {}).get("pause_before")),
                       "reason": "first_entry" if previous is None else "overlap" if overlap else "tiny_negative_clamped" if signed < 0 else "timed_adjacency"})
        previous = row
    return {"entries": result, "invalid_timestamps": invalid,
            "adjacency_scope": "all valid timed canonical entries, including segment fallbacks; no gap before first entry"}


def spaced_sample(rows, count, key=lambda r: (r["start"], r["id"])):
    ordered = sorted(rows, key=key)
    if len(ordered) <= count:
        return ordered
    indices = np.linspace(0, len(ordered)-1, count).round().astype(int)
    return [ordered[i] for i in indices]


def f0_group(rows):
    measured_words = [r for r in rows if eligible(r)]
    return {"total_words": len(rows), "valid_f0": sum(valid_f0(r) for r in rows),
            "missing_f0": sum(not valid_f0(r) for r in rows),
            "valid_percentage": percentage(sum(valid_f0(r) for r in rows), len(rows)),
            "median_duration": median(r.get("duration") for r in rows),
            "median_voiced_fraction": median((r.get("acoustic") or {}).get("voiced_fraction") for r in rows),
            "median_rms": median((r.get("acoustic") or {}).get("rms") for r in rows),
            "status_counts": dict(Counter((r.get("acoustic") or {}).get("status", "missing_acoustic") for r in rows)),
            "eligible_analyzed_words": len(measured_words),
            "eligible_valid_f0_percentage": percentage(sum(valid_f0(r) for r in measured_words), len(measured_words))}


def analyze_f0(rows, config, feature_metadata):
    rms = [r["acoustic"]["rms"] for r in rows if number((r.get("acoustic") or {}).get("rms"))]
    low_rms = float(np.quantile(rms, config.low_rms_quantile)) if rms else None
    entries = []
    for row in rows:
        a = row.get("acoustic") or {}; status = a.get("status")
        if valid_f0(row): reason = "valid_reliable_voiced_frames"
        elif status in ("segment_fallback", "invalid_interval", "too_short", "pitch_error"): reason = status
        elif status == "unvoiced" and a.get("frame_count", 0) > 0: reason = "no_frames_passed_reliability_filter; perceptual_cause_unknown"
        else: reason = "unavailable; cause_not_identifiable"
        entries.append({"word_id": row["id"], "word": row["text"], "start": row["start"], "end": row["end"],
                        "valid_f0": valid_f0(row), "observed_reason": reason,
                        "associations_not_causes": {"very_short_duration": number(row.get("duration")) and row["duration"] < config.very_short_seconds,
                                                    "low_rms": number(a.get("rms")) and low_rms is not None and a["rms"] <= low_rms,
                                                    "low_voiced_fraction": number(a.get("voiced_fraction")) and a["voiced_fraction"] <= config.low_voiced_fraction},
                        "duration": row.get("duration"), "acoustic": deepcopy(a)})
    edges = [0, *config.duration_edges_seconds, math.inf]
    duration_bins = [{"lower_inclusive": left, "upper_exclusive": right if math.isfinite(right) else None,
                      **f0_group([r for r in rows if number(r.get("duration")) and left <= r["duration"] < right])}
                     for left, right in zip(edges, edges[1:])]
    rms_edges = [float(np.quantile(rms, q)) for q in (.25, .5, .75)] if rms else []
    rms_groups = []
    for index in range(4):
        selected = [r for r in rows if number((r.get("acoustic") or {}).get("rms")) and int(np.searchsorted(rms_edges, r["acoustic"]["rms"], side="right")) == index]
        rms_groups.append({"quartile_group": index+1, **f0_group(selected)})
    rms_groups.append({"group": "missing_rms", **f0_group([r for r in rows if not number((r.get("acoustic") or {}).get("rms"))])})
    fractions = [r["acoustic"]["voiced_fraction"] for r in rows if number((r.get("acoustic") or {}).get("voiced_fraction"))]
    framed = [r for r in rows if (r.get("acoustic") or {}).get("frame_count", 0) > 0]
    valid = sum(valid_f0(r) for r in rows)
    sparse = sum(valid_f0(r) and r["acoustic"]["voiced_fraction"] <= config.low_voiced_fraction for r in rows)
    return {"total_entries": len(rows), "valid_count": valid, "valid_percentage": percentage(valid, len(rows)),
            "missing_count": len(rows)-valid, "missing_percentage": percentage(len(rows)-valid, len(rows)),
            "status_counts": dict(Counter((r.get("acoustic") or {}).get("status", "missing_acoustic") for r in rows)),
            "duration_bins": duration_bins, "rms_quartile_edges": rms_edges, "rms_groups": rms_groups,
            "classification_entries": entries, "low_rms_diagnostic_cutoff": low_rms,
            "moderate_rms_diagnostic_cutoff": float(np.quantile(rms, config.moderate_rms_quantile)) if rms else None,
            "duration_binning": "exact serialized durations; left-inclusive/right-exclusive; no production values rounded or rewritten",
            "voiced_fraction": {"all_recorded": quantiles(fractions), "with_complete_frames": quantiles(r["acoustic"]["voiced_fraction"] for r in framed),
                                "valid_f0_only": quantiles(r["acoustic"]["voiced_fraction"] for r in rows if valid_f0(r)),
                                "missing_f0_only": quantiles((r.get("acoustic") or {}).get("voiced_fraction") for r in rows if not valid_f0(r)),
                                "valid_f0_single_frame_count": sum(valid_f0(r) and r["acoustic"]["voiced_frame_count"] == 1 for r in rows),
                                "near_zero_count": sum(v <= config.near_zero_voiced_fraction for v in fractions),
                                "near_one_count": sum(v >= config.near_one_voiced_fraction for v in fractions),
                                "valid_f0_low_support_count": sparse,
                                "diagnostic_cutoffs": {"near_zero": config.near_zero_voiced_fraction, "near_one": config.near_one_voiced_fraction, "low_support": config.low_voiced_fraction},
                                "production_support_rule": "at least one reliable voiced frame; no minimum word-level voiced_fraction",
                                "frame_reliability": {k: feature_metadata.get(k) for k in ("voiced_probability_min", "silence_rms", "fmin_hz", "fmax_hz", "frame_size", "sample_rate")}},
            "likely_explanations": ["Recorded unvoiced status means no frames passed the reliability filter; it does not establish perceptual unvoicing.",
                                    "Short-word and RMS associations are descriptive, not causal; fallbacks/invalid intervals have separate statuses.",
                                    "Word-wise frame analysis and estimator reliability settings can limit coverage; no pitch re-extraction was performed."],
            "unresolved_questions": ["Listen to moderate/high-RMS missing-F0 examples to distinguish unvoiced sounds, timing contamination, and estimator limitations.",
                                     "Review sparse voiced support and unusually high/low estimates before interpreting pitch or emphasis."]}


def analyze_pause(rows, threshold, config, gap_semantics="segment_local"):
    gaps = chronological_gaps(rows, config.gap_tolerance_seconds)
    by_id = {r["id"]: r for r in rows}
    entries = gaps["entries"]
    for g in entries:
        gap = g["diagnostic_global_gap_before"]
        g["would_cross_threshold"] = number(gap) and number(threshold) and gap > threshold
        stored = g["stored_gap_before"]
        g["stored_would_cross_threshold"] = number(stored) and number(threshold) and stored > threshold
        g["gap_difference"] = gap-stored if number(gap) and number(stored) else None
        g["next_word_is_production_eligible"] = eligible(by_id[g["word_id"]])
    within = [g for g in entries if g["previous_word_id"] and not g["segment_boundary"]]
    cross = [g for g in entries if g["segment_boundary"]]
    report = {"current_pause_count": sum(bool((r.get("style") or {}).get("pause_before")) for r in rows), "current_threshold_seconds": threshold,
            "production_gap_behavior": "Within each segment, later words store max(0, original word start - previous corrected word end). First words store 0; fallback entries have no inferred cross-segment silence. Cross-segment gaps are excluded.",
            "production_eligibility": "Detection excludes invalid intervals and segment-fallback entries; threshold distribution uses positive eligible stored gaps.",
            "segment_boundary_count": len(cross), "boundaries_with_positive_temporal_gap": sum(number(g["diagnostic_global_gap_before"]) and g["diagnostic_global_gap_before"] > 0 for g in cross),
            "boundary_gaps_above_existing_threshold": sum(g["would_cross_threshold"] for g in cross),
            "within_segment": quantiles(g["diagnostic_global_gap_before"] for g in within),
            "cross_segment": quantiles(g["diagnostic_global_gap_before"] for g in cross),
            "global_consecutive": quantiles(g["diagnostic_global_gap_before"] for g in entries),
            "stored_within_segment": quantiles(g["stored_gap_before"] for g in within),
            "counterfactual": {"label": "DIAGNOSTIC COUNTERFACTUAL; same existing threshold, no labels changed",
                               "stored_gap_candidates_all_entries": sum(g["stored_would_cross_threshold"] for g in entries),
                               "global_gap_candidates_all_timed_entries": sum(g["would_cross_threshold"] for g in entries),
                               "global_gap_candidates_with_production_eligibility": sum(g["would_cross_threshold"] and g["next_word_is_production_eligible"] for g in entries)},
            "evidence": "Cross-segment positive gaps are absent from stored first-word gaps. This may explain sparse pause labels; meaningfulness requires listening.",
            "entries": entries, "invalid_timestamps": gaps["invalid_timestamps"], "adjacency_scope": gaps["adjacency_scope"]}
    if gap_semantics == "global_chronological_adjacency":
        report["production_gap_behavior"] = "Global chronological adjacency; first null, tiny overlap zero, meaningful overlap explicitly recorded; fallbacks coarse and ineligible."
        report["evidence"] = "Production now includes cross-segment gaps. Raw spacing does not establish perceptual meaningfulness."
    return report


def analyze_rms(rows, mapping):
    measured = [r for r in rows if number((r.get("acoustic") or {}).get("rms"))]
    stats = quantiles((r["acoustic"]["rms"] for r in measured), (0, .01, .05, .1, .25, .5, .75, .9, .95, .99, 1))
    q = stats["quantiles"]; fence = q["0.75"] + 1.5 * (q["0.75"]-q["0.25"]) if measured else None
    boundaries = mapping["volume"]["bin_edges"]
    bins = []
    for weight in (300, 500, 700, 900):
        selected = [r for r in rows if (r.get("visual") or {}).get("font_weight") == weight]
        valid = [r["acoustic"]["rms"] for r in selected if number((r.get("acoustic") or {}).get("rms"))]
        bins.append({"font_weight": weight, "count": len(selected), "percentage_all_entries": percentage(len(selected), len(rows)),
                     "valid_rms_count": len(valid), "missing_rms_count": len(selected)-len(valid),
                     "rms": quantiles(valid, (0, .5, 1))})
    edges = [q["0.25"], q["0.5"], q["0.75"]] if measured else []
    counter = Counter((300, 500, 700, 900)[int(np.searchsorted(edges, r["acoustic"]["rms"], side="right"))] for r in measured)
    return {"distribution": stats, "population": "all finite measured canonical RMS; missing values excluded",
            "equal_range": {"normalization": deepcopy(mapping["volume"]), "exact_internal_boundaries": boundaries,
                            "bin_intervals": [{"weight": w, "lower_inclusive": lo, "upper_exclusive": hi, "includes_maximum": i == 3}
                                              for i, (w, lo, hi) in enumerate(zip((300, 500, 700, 900), [mapping["volume"]["min_rms"], *boundaries], [*boundaries, mapping["volume"]["max_rms"]]))], "bins": bins},
            "quantile_counterfactual": {"label": "DIAGNOSTIC COUNTERFACTUAL; never written to production visuals", "quartile_edges": edges,
                                        "measured_population": len(measured), "counts": {str(w): counter[w] for w in (300, 500, 700, 900)},
                                        "missing_rms_entries_not_assigned": len(rows)-len(measured), "ties": "exact boundaries enter upper bin; quartiles need not have identical counts"},
            "outlier_observation": {"tukey_upper_fence": fence, "above_fence_count": sum(r["acoustic"]["rms"] > fence for r in measured) if fence is not None else 0,
                                    "maximum_above_fence": q["1"] > fence if fence is not None else None,
                                    "interpretation": "A distributional high outlier is not proof of erroneous measurement. Listen to extremes; no bin change made."}}


def clip_bounds(start, end, duration, context=1.5):
    if not all(number(v) for v in (start, end, duration, context)) or context < 0 or duration <= 0 or not 0 <= start <= end <= duration:
        raise ValueError("Event bounds must lie within the source and context must be nonnegative")
    left, right = max(0.0, start-context), min(duration, end+context)
    if right <= left:
        raise ValueError("Event clip contains no time interval")
    return left, right


def punctuation_collisions(rows):
    """Transparent collision criteria; includes adjacent punctuation at pause boundary."""
    result = []
    previous = None
    for r in rows:
        v = r.get("visual") or {}; text = r["text"]
        reasons = []
        suffix = text[-1:] in ".,?!…~"
        if suffix and (v.get("extension_marker") or v.get("emphasis_marker")):
            reasons.append("lexical_terminal_punctuation_adjacent_to_suffix_marker")
        if v.get("emphasis_marker") and text.endswith(v["emphasis_marker"]):
            reasons.append("duplicate_lexical_and_emphasis_marker")
        if v.get("pause_before_marker") and (text[:1] in ".,?!…" or suffix or previous and previous["text"][-1:] in ".,?!…"):
            reasons.append("linguistic_punctuation_near_pause_marker")
        if reasons:
            result.append({"word_id": r["id"], "word": text, "previous_word": previous["text"] if previous else None,
                           "start": r["start"], "reasons": reasons, "visual": deepcopy(v),
                           "rendered_boundary_preview": ((previous["text"] + " ") if previous else "") + ((v.get("pause_before_marker") + " ") if v.get("pause_before_marker") else "") + text + (v.get("extension_marker") or "") + (v.get("emphasis_marker") or ""),
                           "transcript_changed": False})
        previous = r
    return result


def debug_coverage(full_rows, debug, full_mapping):
    words = flatten(debug); pitches = [r["acoustic"]["f0_hz"] for r in words if valid_f0(r)]
    return {"duration": debug["audio"]["duration"], "total_entries": len(words),
            "cues": {label: sum(bool((r.get("style") or {}).get(label)) for r in words) for label in ("extension", "emphasis", "pause_before")},
            "valid_f0": len(pitches), "lowest_f0": min(pitches) if pitches else None, "highest_f0": max(pitches) if pitches else None,
            "low_f0_below_full_median": sum(p < full_mapping["pitch"]["median_hz"] for p in pitches),
            "high_f0_above_full_median": sum(p > full_mapping["pitch"]["median_hz"] for p in pitches),
            "font_weights": dict(Counter(str((r.get("visual") or {}).get("font_weight")) for r in words)),
            "definition": "low/high mean below/above full median; exact endpoints are not required",
            "replaced": False, "experimental_stimulus": False}


class EventSampler:
    def __init__(self, rows, thresholds, config):
        self.rows = rows; self.by_id = {r["id"]: r for r in rows}
        self.thresholds = thresholds; self.config = config; self.events = []

    def add(self, category, subgroup, selected, judgment_type, reason, gap_lookup=None):
        events = []
        for row in selected:
            event_id = f"{category}_{subgroup}_{row['id']}"
            gap = gap_lookup.get(row["id"]) if gap_lookup else None
            event = {"event_id": event_id, "canonical_word_id": row["id"], "segment_id": row["segment_id"],
                     "category": category, "subgroup": subgroup, "judgment_type": judgment_type,
                     "word": row["text"], "start": row["start"], "end": row["end"], "duration": row.get("duration"),
                     "gap_before": row.get("pause_before"), "acoustic": deepcopy(row.get("acoustic")),
                     "derived": deepcopy(row.get("derived")), "detector_output": deepcopy(row.get("style")),
                     "visual": deepcopy(row.get("visual")), "thresholds": deepcopy(self.thresholds),
                     "sampling_reason": reason, "diagnostic_gap": deepcopy(gap),
                     "focus_start": min(row["start"], gap["previous_end"]) if gap and number(gap.get("previous_end")) else row["start"],
                     "focus_end": row["end"]}
            if judgment_type == "emphasis":
                a = row.get("acoustic") or {}
                event["threshold_margins"] = {"f0_hz": a.get("f0_hz")-self.thresholds["emphasis_pitch_hz"] if number(a.get("f0_hz")) and number(self.thresholds.get("emphasis_pitch_hz")) else None,
                                              "rms": a.get("rms")-self.thresholds["emphasis_rms"] if number(a.get("rms")) and number(self.thresholds.get("emphasis_rms")) else None}
            self.events.append(event); events.append(event)
        return events

    def sample(self, f0_report, pause_report, mapping):
        rows=self.rows; n=self.config.examples_per_group; groups={}; valid=[r for r in rows if valid_f0(r)]
        missing=[r for r in rows if not valid_f0(r)]
        low, high = [float(np.quantile([r["acoustic"]["f0_hz"] for r in valid], q)) for q in (.25,.75)] if valid else [None,None]
        median_pitch=mapping["pitch"]["median_hz"]
        for subgroup, selected, reason in [
            ("f0_low", spaced_sample([r for r in valid if r["acoustic"]["f0_hz"] <= low], n, key=lambda r:(r["acoustic"]["f0_hz"],r["id"])), "spaced across lower F0 quartile"),
            ("f0_median", sorted(valid,key=lambda r:(abs(r["acoustic"]["f0_hz"]-median_pitch),r["id"]))[:n], "closest to full median F0"),
            ("f0_high", spaced_sample([r for r in valid if r["acoustic"]["f0_hz"] >= high],n,key=lambda r:(r["acoustic"]["f0_hz"],r["id"])), "spaced across upper F0 quartile"),
            ("f0_missing_moderate_high_rms", spaced_sample([r for r in missing if number((r.get("acoustic") or {}).get("rms")) and r["acoustic"]["rms"] >= f0_report["moderate_rms_diagnostic_cutoff"]], n), "missing F0 with RMS at/above diagnostic moderate cutoff; cause unknown"),
            ("f0_missing_low_rms", spaced_sample([r for r in missing if number((r.get("acoustic") or {}).get("rms")) and r["acoustic"]["rms"] <= f0_report["low_rms_diagnostic_cutoff"]], n), "missing F0 in bottom RMS quartile; association only"),
            ("f0_missing_short", spaced_sample([r for r in missing if 0 < r["duration"] < self.config.very_short_seconds], n), "missing F0 in positive intervals below diagnostic short-duration cutoff"),
        ]:
            groups[subgroup]=self.add("f0",subgroup,selected,"f0",reason)
        packages={"f0_examples":groups}
        rms_groups={}
        for weight in (300,500,700,900):
            selected=spaced_sample([r for r in rows if (r.get("visual") or {}).get("font_weight")==weight and number((r.get("acoustic") or {}).get("rms"))],n,key=lambda r:(r["acoustic"]["rms"],r["id"]))
            rms_groups[str(weight)]=self.add("rms",f"rms_{weight}",selected,"volume","spaced measured RMS examples within current production font weight")
        packages["rms_examples"]=rms_groups
        extensions=[r for r in rows if (r.get("style") or {}).get("extension")]
        selected=[]; seen=set(); reasons={}
        def include(candidates, reason):
            for r in candidates:
                reasons.setdefault(r["id"],[]).append(reason)
                if r["id"] not in seen and len(selected)<self.config.extension_examples:
                    selected.append(r);seen.add(r["id"])
        include(sorted(extensions,key=lambda r:(-r["derived"]["duration_per_syllable"],r["id"]))[:n],"highest duration-per-syllable")
        include(sorted(extensions,key=lambda r:(r["derived"]["duration_per_syllable"],r["id"]))[:n],"near-threshold positive")
        include(sorted(extensions,key=lambda r:(r["acoustic"]["rms"],r["id"]))[:n],"lowest-RMS positive")
        typical = median(r["derived"]["duration_per_syllable"] for r in extensions)
        include(sorted(extensions,key=lambda r:(abs(r["derived"]["duration_per_syllable"]-typical),r["id"]))[:3],"typical positive nearest positive-proxy median")
        for count in sorted({r["derived"]["korean_syllable_count"] for r in extensions}):
            include(spaced_sample([r for r in extensions if r["derived"]["korean_syllable_count"]==count],1),f"Hangul length {count}")
        include(spaced_sample(extensions,self.config.extension_examples),"chronologically representative positive")
        include(extensions,"fill remaining deterministic positive sample")
        packages["extension_examples"]=self.add("extension","positive",selected,"extension","multiple deterministic criteria")
        for event in packages["extension_examples"]:event["sampling_reasons"]=reasons[event["canonical_word_id"]]
        packages["emphasis_examples"]=self.add("emphasis","positive",[r for r in rows if (r.get("style") or {}).get("emphasis")],"emphasis","all detected emphasis events")
        gap_lookup={g["word_id"]:g for g in pause_report["entries"]}
        within=[g for g in pause_report["entries"] if g["previous_word_id"] and not g["segment_boundary"] and not g["current_pause_label"] and number(g["diagnostic_global_gap_before"]) and g["diagnostic_global_gap_before"]>0]
        cross=[g for g in pause_report["entries"] if g["segment_boundary"] and number(g["diagnostic_global_gap_before"]) and g["diagnostic_global_gap_before"]>0]
        above=[g for g in pause_report["entries"] if g["would_cross_threshold"]]
        chosen={}
        for g in [g for g in pause_report["entries"] if g["current_pause_label"]]+sorted(within,key=lambda g:(-g["diagnostic_global_gap_before"],g["word_id"]))[:n]+sorted(cross,key=lambda g:(-g["diagnostic_global_gap_before"],g["word_id"]))[:n]+spaced_sample([self.by_id[g["word_id"]] for g in above],n):
            word_id=g.get("word_id",g.get("id"));chosen[word_id]=self.by_id[word_id]
        packages["pause_examples"]={"sampled_events":self.add("pause","gap_review",list(chosen.values()),"pause","detected pause, largest undetected within gaps, largest cross gaps, spaced global candidates",gap_lookup),
                                    "all_global_gaps_above_threshold":above, "largest_undetected_within_segment":sorted(within,key=lambda g:-g["diagnostic_global_gap_before"])[:n],
                                    "largest_cross_segment":sorted(cross,key=lambda g:-g["diagnostic_global_gap_before"])[:n]}
        thresholds=self.thresholds; near={}
        ext_neg=[r for r in rows if eligible(r) and not (r.get("style") or {}).get("extension") and number((r.get("derived") or {}).get("duration_per_syllable")) and number(thresholds.get("extension_duration_per_syllable")) and r["derived"]["duration_per_syllable"]<=thresholds["extension_duration_per_syllable"] and r["acoustic"]["rms"]>thresholds["extension_min_rms"]]
        near["extension"]=self.add("near_threshold","extension",sorted(ext_neg,key=lambda r:(thresholds["extension_duration_per_syllable"]-r["derived"]["duration_per_syllable"],r["id"]))[:n],"extension","duration just at/below strict threshold; RMS passes")
        for feature,key,other,other_key in [("f0_hz","emphasis_pitch_hz","rms","emphasis_rms"),("rms","emphasis_rms","f0_hz","emphasis_pitch_hz")]:
            candidates=[r for r in rows if eligible(r) and not (r.get("style") or {}).get("emphasis") and number(r["acoustic"].get(feature)) and number(thresholds.get(key)) and number(r["acoustic"].get(other)) and number(thresholds.get(other_key)) and r["acoustic"][feature]<=thresholds[key] and r["acoustic"][other]>thresholds[other_key]]
            near["emphasis_"+feature]=self.add("near_threshold","emphasis_"+feature,sorted(candidates,key=lambda r:(thresholds[key]-r["acoustic"][feature],r["id"]))[:n],"emphasis",feature+" just at/below strict threshold; other conjunct passes")
        pause_neg=[r for r in rows if eligible(r) and not (r.get("style") or {}).get("pause_before") and number(r.get("pause_before")) and number(thresholds.get("pause_gap_seconds")) and 0<r["pause_before"]<=thresholds["pause_gap_seconds"]]
        near["pause"]=self.add("near_threshold","pause",sorted(pause_neg,key=lambda r:(thresholds["pause_gap_seconds"]-r["pause_before"],r["id"]))[:n],"pause","positive stored gap just at/below threshold",gap_lookup)
        packages["near_threshold_examples"]=near
        visual={}
        for subgroup, candidates, kind in [("lowest_pitch", sorted(valid,key=lambda r:r["acoustic"]["f0_hz"])[:1],"f0"),
                                           ("median_pitch",sorted(valid,key=lambda r:abs(r["acoustic"]["f0_hz"]-median_pitch))[:1],"f0"),
                                           ("highest_pitch",sorted(valid,key=lambda r:-r["acoustic"]["f0_hz"])[:1],"f0")]:
            visual[subgroup]=self.add("visual",subgroup,candidates,kind,"representative mapped appearance")
        for weight in (300,500,700,900):
            visual[f"weight_{weight}"]=self.add("visual",f"weight_{weight}",[self.by_id[rms_groups[str(weight)][0]["canonical_word_id"]]] if rms_groups[str(weight)] else [],"volume","current mapped font weight")
        for label in ("extension","emphasis","pause_before"):
            visual[label]=self.add("visual",label,[r for r in rows if (r.get("style") or {}).get(label)][:1],"pause" if label=="pause_before" else label,"detected visual cue",gap_lookup if label=="pause_before" else None)
        packages["visual_examples"]=visual
        return packages


def analyze_timeline(full, debug, config):
    """Return diagnostics and sampled review events, without changing either input."""
    if full.get("metadata",{}).get("debug_clip"):
        raise ValueError("Diagnostics require the authoritative full recording")
    rows=flatten(full); metadata=full["metadata"]
    thresholds=metadata["speech_style_analysis"]["thresholds"];mapping=metadata["visual_mapping"]
    f0=analyze_f0(rows,config,metadata["audio_features"]);pause=analyze_pause(rows,thresholds["pause_gap_seconds"],config,metadata.get("timing",{}).get("gap_semantics","segment_local"));rms=analyze_rms(rows,mapping)
    sampler=EventSampler(rows,thresholds,config);packages=sampler.sample(f0,pause,mapping)
    report={"milestone":"5.5", "scope":"diagnostic_only; no production changes", "source_audio":metadata["source_audio"],
            "configuration":asdict(config), "production_thresholds":deepcopy(thresholds), "production_visual_mapping":deepcopy(mapping),
            "A_f0":{k:v for k,v in f0.items() if k!="classification_entries"},
            "B_pause":{k:v for k,v in pause.items() if k!="entries"}, "C_rms":rms,
            "D_detection":{"counts":{label:sum(bool((r.get("style") or {}).get(label)) for r in rows) for label in ("extension","emphasis","pause_before")},
                           "sample_counts":dict(Counter(e["category"] for e in sampler.events)),
                           "sampling":"deterministic rankings and spaced samples; not a random or representative research sample", "all_emphasis_included":True},
            "E_visualization":{"examples":packages["visual_examples"], "punctuation_collisions":{"count":len(punctuation_collisions(rows)),"criteria":"terminal lexical punctuation with suffix cue, or linguistic punctuation at/near pause boundary", "events":punctuation_collisions(rows)},
                               "debug_clip_coverage":debug_coverage(rows,debug,mapping) if debug else None},
            "F_recommendations":[{"classification":"no action needed","finding":"Null F0 maps to white; semantic and raw data remain separate.","implemented":False},
                                  {"classification":"validate manually","finding":"Listen to all emphasis, representative extension, global gaps, and missing-F0/volume examples.","implemented":False},
                                  {"classification":"parameter/design issue for later milestone","finding":"Cross-segment gap omission is documented behavior, not established corruption; assess pause semantics before proposing changes.","implemented":False},
                                  {"classification":"parameter/design issue for later milestone","finding":"Equal-range versus quartile counts are diagnostic comparisons; no production bin or threshold change is justified by counts alone.","implemented":False},
                                  {"classification":"expected limitation of word-level prototype","finding":"Word-average syllable duration, word-wise F0 frames, and segment fallbacks limit interpretation.","implemented":False}],
            "stored_rule_consistency": stored_rule_consistency(full),
            "objective_software_bug_found":False,"production_behavior_changed":False,
            "optional_validation_compilation":{"created":False,"reason":"Category-indexed event clips provide all channels directly; a concatenated recording would duplicate them and obscure context."}}
    return {"report":report,"packages":packages,"events":sampler.events,"f0_entries":f0["classification_entries"],"gap_entries":pause["entries"]}


def stored_rule_consistency(full):
    """Check stored decisions against existing pure functions; do not apply them.

    A discrepancy is diagnostic evidence, not an automatic declaration of a bug
    (e.g. manually authored data can deliberately differ from automatic rules).
    """
    from backend.schemas import Timeline
    from backend.speech_style import detect_word_styles
    from backend.ahn_mapping import MappingConfig, map_visual
    t=Timeline.from_dict(full); mapping=t.metadata["visual_mapping"]
    p=mapping["pitch"]; v=mapping["volume"]; markers=mapping["punctuation"]
    config=MappingConfig(p["low_color"],p["neutral_color"],p["high_color"],tuple(v["font_weights"]),
                         {k:markers[k] for k in ("extension","emphasis","pause_before")},tuple(markers["suffix_order"]))
    threshold=t.metadata["speech_style_analysis"]["thresholds"]
    labels=[]; visuals=[]; total=0
    for segment in t.segments:
        for word in segment.words:
            total+=1
            if asdict(detect_word_styles(word,threshold))!=asdict(word.style):labels.append(word.id)
            if asdict(map_visual(word.acoustic,word.style,t.normalization,config=config))!=asdict(word.visual):visuals.append(word.id)
    return {"entries_checked":total,"label_discrepancy_ids":labels,"visual_discrepancy_ids":visuals,
            "method":"existing pure detectors/mappers with stored thresholds and stored mapping constants; no writes, retuning, or extraction",
            "interpretation":"discrepancies require investigation; no bug or parameter correction is automatically inferred"}


def validate_events(events, full):
    ids={r["id"] for r in flatten(full)};event_ids=[]
    for event in events:
        if event["canonical_word_id"] not in ids:
            raise ValueError("Validation event references an unknown canonical word")
        event_ids.append(event["event_id"])
        clip_bounds(event["focus_start"],event["focus_end"],full["audio"]["duration"],0)
    if len(event_ids)!=len(set(event_ids)):
        raise ValueError("Validation event IDs must be unique")
