"""Replay a real recording through live chunks; measure, never invent accuracy."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from backend.audio_features import load_audio
from backend.live import LiveConfig, LiveSession, Models, RATE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audio', default='data/audio/korean_sample.wav')
    parser.add_argument('--seconds', type=float, default=8)
    parser.add_argument('--skip-partials', action='store_true', help='Compare final-only inference cost')
    parser.add_argument('--model', help='Live ASR name or repository-relative local path')
    parser.add_argument('--pitch-backend', choices=('yin','pyin'))
    parser.add_argument('--output', default='data/validation/live_benchmark.json')
    args = parser.parse_args()
    config = LiveConfig.load()
    if args.model:
        config = replace(config, stt_model=args.model)
    if args.pitch_backend:
        config = replace(config, pitch_backend=args.pitch_backend)
    if args.skip_partials:
        config = replace(config, partial_interval_seconds=config.max_utterance_seconds)
    samples = load_audio(args.audio, RATE).waveform[:int(args.seconds*RATE)]
    began = time.perf_counter()
    models = Models(config)
    model_load = time.perf_counter()-began
    print(f'Models loaded in {model_load:.2f}s; alignment={models.provider is not None}', flush=True)
    session = LiveSession(models, config)
    results = []
    began = time.perf_counter()
    size = int(config.chunk_seconds*RATE)
    for sequence, start in enumerate(range(0, len(samples), size)):
        response = session.feed(samples[start:start+size], sequence)
        results.append(response)
        print(f'Chunk {sequence}: {response["metrics"]["processing_ms"]:.0f}ms; events={len(response["events"])}', flush=True)
    results.append(session.feed(np.empty(0, dtype='f4'), session.sequence, True))
    runtime = time.perf_counter()-began
    finals = [event for response in results for event in response['events'] if event['final']]
    words = [word for event in finals for word in event['words']]
    report = dict(config=asdict(config), audio=Path(args.audio).name, audio_seconds=len(samples)/RATE,
        model_load_seconds=model_load, runtime_seconds=runtime, realtime_factor=runtime/(len(samples)/RATE),
        alignment_available=models.provider is not None, alignment_error=models.alignment_error,
        final_events=len(finals), words=len(words), syllable_words=sum(w['granularity']=='syllable' for w in words),
        scope='recorded PCM replay; not physical microphone listening or alignment quality validation',
        results=results)
    output = ROOT/args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(f'RTF={report["realtime_factor"]:.2f}; syllable words={report["syllable_words"]}/{len(words)}; report={args.output}', flush=True)


if __name__ == '__main__': main()
