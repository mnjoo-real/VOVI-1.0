import argparse
from pathlib import Path
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.schemas import Timeline
from backend.speech_style import event_list

parser = argparse.ArgumentParser(description="List candidate styles for listening inspection; no visualization mapping")
parser.add_argument("--timeline", required=True, type=Path)
args = parser.parse_args()
timeline = Timeline.load(args.timeline)
print("Thresholds:", timeline.metadata.get("speech_style_analysis", {}).get("thresholds"))
for event in event_list(timeline):
    print(f"{event['start']:.2f}–{event['end']:.2f} s | {event['word']} | {','.join(event['styles'])} | {event['acoustic']} | {event['derived']}")
