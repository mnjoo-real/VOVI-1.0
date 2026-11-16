"""Add selected-provider emotion metadata to a COPY of a canonical replay timeline."""
import argparse
import json
from pathlib import Path
import sys
import time
import hashlib
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.audio_features import load_audio
from backend.emotion import load_emotion_provider
from backend.schemas import Timeline

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timeline', required=True)
    parser.add_argument('--audio', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--limit',type=int,help='Optional diagnostic subset, never full coverage')
    parser.add_argument('--cache',type=Path,help='Optional resumable SER cache; defaults beside output')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        raise ValueError('Diagnostic limit must be positive')
    source, output = Path(args.timeline).resolve(), Path(args.output).resolve()
    if source == output:
        raise ValueError('Use a distinct output timeline to preserve the canonical source')
    data = json.loads(source.read_text(encoding='utf-8'))
    Timeline.from_dict(data)
    if not all(key in data['audio'] for key in ('src','duration')):
        raise ValueError('Timeline must reference canonical source audio')
    expected = data['metadata'].get('source_audio')
    if expected and Path(args.audio).name != expected:
        raise ValueError('Emotion source audio must match canonical timeline source')
    if data['metadata'].get('debug_clip'):
        raise ValueError('Analyze the full-source timeline before deriving debug excerpts')
    samples = load_audio(args.audio,16000).waveform
    if abs(len(samples)/16000-data['audio']['duration']) > .1:
        raise ValueError('Source audio duration does not match timeline')
    began = time.perf_counter()
    model = load_emotion_provider()
    cache_path=args.cache or output.with_suffix('.ser-cache.json')
    identity=dict(timeline_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        audio_sha256=hashlib.sha256(Path(args.audio).read_bytes()).hexdigest(),provider=model.metadata,
        config=vars(model.config),implementation_sha256=hashlib.sha256((ROOT/'backend/embedding_ser.py').read_bytes()).hexdigest())
    cached=json.loads(cache_path.read_text(encoding='utf-8')) if cache_path.exists() else None
    if cached and cached['identity']!=identity:
        raise ValueError('SER cache provenance changed; use a separate cache/output path')
    stored=cached['segments'] if cached else {}
    results = {}
    cache_path.parent.mkdir(parents=True,exist_ok=True)
    segments = data['segments'][:args.limit] if args.limit is not None else data['segments']
    for index, segment in enumerate(segments):
        first,last = round(segment['start']*16000),round(segment['end']*16000)
        eid=segment['id']
        results[eid] = stored[eid] if eid in stored else model.analyze(samples[first:last],segment['text'])
        stored[eid]=results[eid]
        cache_path.write_text(json.dumps(dict(identity=identity,segments=stored),ensure_ascii=False,allow_nan=False),encoding='utf-8')
        print(f'Emotion {index+1}/{len(segments)}: {results[eid]["status"]}; label={results[eid].get("candidate_label")} emoji={results[eid].get("emoji_id")} ms={results[eid].get("processing_ms",0):.0f}',flush=True)
    data['metadata']['emotion'] = dict(**model.metadata,segments=results,
        scope='diagnostic_subset' if args.limit is not None else 'full_recording',
        analyzed_segments=len(results),total_segments=len(data['segments']),runtime_seconds=time.perf_counter()-began)
    # Keep the same audio even when the copied JSON is stored in another directory.
    import os
    from urllib.parse import unquote, quote
    audio_source = (source.parent/unquote(data['audio']['src'])).resolve()
    data['audio']['src'] = quote(Path(os.path.relpath(audio_source,output.parent)).as_posix())
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print('Saved '+output.name,flush=True)

if __name__ == '__main__': main()
