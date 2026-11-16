"""Native decoded samples for listening only; no feature analysis or DSP."""
import math
from pathlib import Path
import re

from backend.validation import clip_bounds


def safe_filename(event):
    identifier = re.sub(r"[^A-Za-z0-9_-]", "_", event["event_id"]).strip("._")[:150]
    if not identifier:
        raise ValueError("Event ID cannot produce a portable filename")
    return f"{identifier}_{event['start']:.2f}s.wav"


def write_event_clips(source, output, events, duration, context):
    """One sequential native-rate decode, writing all overlapping windows.

    The conversion matches debug_clip's PyAV float-planar/native-layout path.
    Only clip files are generated; analyzed values remain copied from full data.
    """
    import av
    import soundfile as sf
    output = Path(output)
    jobs = []; open_files = []; cursor = 0
    with av.open(str(source)) as container:
        stream = container.streams.audio[0]
        rate = stream.codec_context.sample_rate; layout = stream.codec_context.layout
        channels = len(layout.channels)
        paths = set()
        for event in events:
            start, end = clip_bounds(event["focus_start"], event["focus_end"], duration, context)
            first, last = round(start * rate), min(round(end * rate), math.floor(duration * rate))
            group = event.get("category")
            folder = group if group in ("extension", "emphasis", "pause", "near_threshold", "visual", "f0_comparison", "new_pauses", "rms_top") else event["subgroup"]
            folder = re.sub(r"[^A-Za-z0-9_-]", "_", folder)
            path = output / "audio" / folder / safe_filename(event)
            if path.resolve() == Path(source).resolve() or path in paths or last <= first:
                raise ValueError("Clip paths must be distinct, nonempty, and preserve the source")
            paths.add(path); path.parent.mkdir(parents=True, exist_ok=True)
            event["clip"] = {"audio_path": path.relative_to(output).as_posix(), "source_start": first/rate,
                             "source_end": last/rate, "duration": (last-first)/rate,
                             "event_offset_seconds": event["start"]-first/rate,
                             "sample_rate": rate, "channels": channels, "sample_count": last-first,
                             "format": "WAV IEEE FLOAT32", "processing": "native rate/channels; decode/float representation only; no DSP",
                             "context_seconds_requested": context, "experimental_stimulus": False}
            jobs.append({"first": first, "last": last, "written": 0, "event": event, "path": path})
        jobs.sort(key=lambda job: (job["first"], job["event"]["event_id"]))
        pending = iter(jobs); upcoming = next(pending, None); active = []
        maximum = max((j["last"] for j in jobs), default=0)
        resampler = av.AudioResampler(format="fltp", layout=layout, rate=rate)

        def consume(frame):
            nonlocal cursor, upcoming
            samples = frame.to_ndarray(); end = cursor+samples.shape[1]
            while upcoming and upcoming["first"] < end:
                upcoming["writer"] = sf.SoundFile(str(upcoming["path"]), "w", samplerate=rate, channels=channels, format="WAV", subtype="FLOAT")
                open_files.append(upcoming["writer"]); active.append(upcoming); upcoming = next(pending, None)
            for job in list(active):
                left, right = max(cursor, job["first"]), min(end, job["last"])
                if right > left:
                    job["writer"].write(samples[:, left-cursor:right-cursor].T)
                    job["written"] += right-left
                if end >= job["last"]:
                    job["writer"].close(); active.remove(job)
            cursor = end

        try:
            if jobs:
                for decoded in container.decode(stream):
                    for frame in resampler.resample(decoded):
                        consume(frame)
                    if cursor >= maximum:
                        break
                if cursor < maximum:
                    for frame in resampler.resample(None):
                        consume(frame)
        finally:
            for writer in open_files:
                if not writer.closed:
                    writer.close()
        if any(job["written"] != job["last"]-job["first"] for job in jobs):
            raise ValueError("An event clip exceeded usable decoded source samples")
    return {"clip_count": len(jobs), "decode_passes": 1 if jobs else 0, "sample_rate": rate, "channels": channels,
            "source_container": container.format.name, "native_samples_preserved": True, "features_recomputed": False}
