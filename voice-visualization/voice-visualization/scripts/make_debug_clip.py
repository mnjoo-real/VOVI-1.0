import argparse
from dataclasses import replace
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.debug_clip import DebugClipConfig, make_debug_clip


def main():
    parser = argparse.ArgumentParser(description="Create a development clip from full-recording analysis; no ASR or recalibration")
    parser.add_argument("--timeline", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output-audio", type=Path, required=True)
    parser.add_argument("--output-timeline", type=Path, required=True)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "config/debug_clip.yaml")
    parser.add_argument("--duration", type=float)
    args = parser.parse_args()
    try:
        config = DebugClipConfig.load(args.config)
        if args.duration is not None:
            config = replace(config, duration=args.duration)
        metadata = make_debug_clip(args.timeline, args.audio, args.output_audio, args.output_timeline, config, args.metadata)
        print(f"[Debug] Source: {metadata['source_start']:.3f}–{metadata['source_end']:.3f} s; duration: {metadata['duration']:.3f} s; score: {metadata['selection_score']:.4f}")
        print("[Debug] Full-source thresholds retained; output preserves source rate/channels; development only")
    except Exception as error:
        print(f"Debug clip failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
