"""Global temporal adjacency, independent of caption segment organization."""
import math

GAP_EPSILON_SECONDS = 1e-6


def global_gaps(rows, epsilon=GAP_EPSILON_SECONDS):
    """Analysis view only. Fallbacks participate as coarse spoken intervals.

    Invalid/missing times are unavailable and excluded from adjacency. Zero-length
    entries retain known timing; acoustic eligibility remains a separate rule.
    """
    if not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError("Gap epsilon must be finite and nonnegative")
    def valid(row):
        a, b = row.get("start"), row.get("end")
        return (all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in (a, b))
                and 0 <= a <= b)
    ordered = sorted((r for r in rows if valid(r)), key=lambda r: (r["start"], r["end"], r["id"]))
    result = {r["id"]: {"gap_before": None, "overlap_before": None, "signed_gap": None,
                         "previous_id": None, "next_id": None, "segment_boundary": None,
                         "timing_available": False} for r in rows}
    for i, row in enumerate(ordered):
        previous = ordered[i-1] if i else None
        signed = row["start"] - previous["end"] if previous else None
        tiny = signed is not None and signed < 0 and (signed >= -epsilon or math.isclose(signed, -epsilon, rel_tol=1e-9, abs_tol=0))
        result[row["id"]] = {
            "gap_before": max(0.0, signed) if signed is not None else None,
            "overlap_before": -signed if signed is not None and signed < 0 and not tiny else None,
            "signed_gap": signed, "tiny_overlap_clamped": tiny,
            "previous_id": previous["id"] if previous else None,
            "next_id": ordered[i+1]["id"] if i+1 < len(ordered) else None,
            "segment_boundary": previous["segment_id"] != row["segment_id"] if previous else None,
            "timing_available": True,
        }
    return result


def apply_global_gaps(timeline):
    rows = [{"id": w.id, "start": w.start, "end": w.end, "segment_id": s.id}
            for s in timeline.segments for w in s.words]
    measurements = global_gaps(rows)
    for segment in timeline.segments:
        for word in segment.words:
            word.pause_before = measurements[word.id]["gap_before"]
            word.overlap_before = measurements[word.id]["overlap_before"]
    timeline.metadata["timing"] = {
        "gap_semantics": "global_chronological_adjacency", "raw_gap_field": "word.pause_before",
        "analysis_order": ["start", "end", "id"], "epsilon_seconds": GAP_EPSILON_SECONDS,
        "first_gap": None, "overlap_policy": "gap zero; overlap_before positive for signed gap < -epsilon",
        "epsilon_roundoff": "relative tolerance 1e-9 at the epsilon boundary only",
        "fallback_policy": "reliable segment bounds participate as coarse spoken intervals; no internal word gaps; ineligible for style detection",
        "segments": "caption organization only; stored hierarchy is not reordered",
    }
    return measurements
