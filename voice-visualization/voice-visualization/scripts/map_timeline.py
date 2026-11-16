"""Map stored full/debug analysis without transcription or audio measurement."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.ahn_mapping import MappingConfig, apply_visual_mapping, save_visualization_report
from backend.schemas import Timeline


def save(timeline, path):
    # Preserve even serialized floating-point durations exactly. Only the mapping
    # fields are replaced; loading a schema may recompute end-start internally.
    data = json.loads(path.read_text(encoding="utf-8"))
    for segment, mapped_segment in zip(data["segments"], timeline.segments):
        for word, mapped_word in zip(segment["words"], mapped_segment.words):
            word["visual"] = asdict(mapped_word.visual)
            for unit, mapped_unit in zip(word.get("units", []), mapped_word.units):
                unit["visual"] = asdict(mapped_unit.visual) if mapped_unit.visual else None
    data["metadata"] = timeline.metadata
    Timeline.from_dict(data)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    save_visualization_report(timeline, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeline", type=Path, required=True, help="Authoritative full timeline to enrich in place")
    parser.add_argument("--debug-timeline", type=Path, help="Existing derived timeline to enrich using the full context")
    parser.add_argument("--config", type=Path, default=ROOT / "config/ahn.yaml")
    args = parser.parse_args()
    try:
        paths = [p.resolve() for p in (args.timeline, args.debug_timeline) if p]
        if len(paths) != len(set(paths)) or any(p.suffix.lower() != ".json" for p in paths):
            raise ValueError("Mapping inputs must be distinct JSON timelines")
        full = Timeline.load(args.timeline)
        debug = Timeline.load(args.debug_timeline) if args.debug_timeline else None
        if debug and not debug.metadata.get("debug_clip"):
            raise ValueError("--debug-timeline requires a derived development subset")
        config = MappingConfig.load(args.config)
        report = apply_visual_mapping(full, config=config)
        if debug:
            apply_visual_mapping(debug, full_context=full, config=config)
        # Validate both before replacing either input; no condition-specific transcripts.
        for t in (full, debug):
            if t:
                Timeline.from_dict(asdict(t))
        save(full, args.timeline)
        if debug:
            debug.metadata["debug_clip"]["source_timeline_sha256"] = hashlib.sha256(args.timeline.read_bytes()).hexdigest()
            save(debug, args.debug_timeline)
        print(f"[Mapping] {report['total_words']} words; weights: {report['font_weight_counts']}; cues: {report['cue_counts']}")
        print("[Mapping] Full-source normalization retained; no ASR, audio extraction, or detection rerun")
    except Exception as error:
        print(f"Mapping failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
