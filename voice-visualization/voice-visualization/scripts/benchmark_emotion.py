"""Real-model emotion smoke/latency check, without claiming ground-truth accuracy."""
import argparse
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.emotion import KoreanEmotionFusion
from backend.audio_features import load_audio

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audio',default='data/audio/korean_sample.wav')
    parser.add_argument('--timeline',default='data/processed/sample_timeline.json')
    parser.add_argument('--output',default='data/validation/emotion_real_model_report.json')
    args=parser.parse_args()
    timeline=json.loads(Path(args.timeline).read_text(encoding='utf-8'))
    segment=timeline['segments'][0]
    samples=load_audio(args.audio,16000).waveform
    if timeline['metadata'].get('source_audio') != Path(args.audio).name:
        raise ValueError('Use a timeline and audio from the same source')
    began=time.perf_counter()
    model=KoreanEmotionFusion()
    load_seconds=time.perf_counter()-began
    print(f'Emotion models ready in {load_seconds:.2f}s on {model.device}',flush=True)
    audio=samples[round(segment['start']*16000):round(segment['end']*16000)]
    prediction=model.analyze(audio,segment['text'])
    # Semantic contradiction probe is diagnostic only, not a correctness label.
    contrast=model.analyze(audio,'오늘 너무 행복하고 즐거워요!')
    report=dict(status='PASS',scope='real Korean PCM and shared canonical transcript; no human emotion ground truth',
        source_audio=Path(args.audio).name,segment_id=segment['id'],transcript=segment['text'],
        load_seconds=load_seconds,audio_seconds=len(audio)/16000,
        metadata=model.metadata,prediction=prediction,contrast_text_prediction=contrast,
        accuracy_accepted=False)
    Path(args.output).write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(f'Real multimodal inference: {prediction["status"]}; {prediction["processing_ms"]:.0f}ms',flush=True)

if __name__=='__main__': main()
