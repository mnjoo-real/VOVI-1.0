"""Video-only bounded timestamp recovery; canonical offline policy is unchanged."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def bounded_video_result(result):
    """Intersect segment intervals with real PCM bounds and prior accepted end.

    Never stretch audio duration or invent proportional word/syllable timings.
    Keep original word times so the existing conservative word fallback applies
    when clipping invalidates them. Record every correction/drop with raw text.
    """
    result = deepcopy(result)
    kept, changes = [], []
    previous_end = 0.
    for index, segment in enumerate(result.segments, 1):
        start = max(0., previous_end, segment.start)
        end = min(result.duration, segment.end)
        if start != segment.start or end != segment.end or end <= start:
            changes.append(dict(segment=index, text=segment.text,
                original_start=segment.start, original_end=segment.end,
                start=start if end > start else None, end=end if end > start else None,
                action='clip' if end > start else 'drop_no_valid_interval'))
        if end <= start:
            continue
        kept.append(replace(segment, start=start, end=end))
        previous_end = end
    result.segments = kept
    if changes:
        warning = 'VIDEO_TIMESTAMP_RECOVERY '+json.dumps(dict(
            policy='intersect PCM bounds and previous segment end; retain original word times',
            duration=result.duration, changes=changes), ensure_ascii=False)
        result.warnings.append(warning)
        print(warning, flush=True)
    return result


def main():
    from backend import live
    from scripts import benchmark_gpu_pipeline
    original = live.build_timeline

    def video_timeline(result, *args, **kwargs):
        return original(bounded_video_result(result), *args, **kwargs)

    live.build_timeline = video_timeline
    try:
        benchmark_gpu_pipeline.main()
    finally:
        live.build_timeline = original


if __name__ == '__main__':
    main()
