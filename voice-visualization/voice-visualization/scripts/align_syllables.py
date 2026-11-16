"""Enrich an existing analyzed full timeline; no STT/acoustic/style/mapping reruns."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.syllable_alignment import AlignmentConfig, align_timeline, inherit_debug, assert_invariant, file_hash
from backend.alignment_report import alignment_report
from scripts.migrate_continuous_f0 import atomic_batch, encoded


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audio',type=Path,default=ROOT/'data/audio/speech_full.wav')
    parser.add_argument('--timeline',type=Path,default=ROOT/'data/processed/speech_full_timeline.json')
    parser.add_argument('--debug-timeline',type=Path,default=ROOT/'data/processed/speech_debug_timeline.json')
    parser.add_argument('--config',type=Path,default=ROOT/'config/alignment.yaml')
    parser.add_argument('--cache',type=Path,default=ROOT/'data/processed/speech_full_syllable_alignment.json')
    parser.add_argument('--allow-model-download',action='store_true')
    parser.add_argument('--download-model-only',action='store_true')
    args=parser.parse_args();config=AlignmentConfig.load(args.config)
    if args.download_model_only:
        from backend.syllable_alignment import KoreanCTCProvider
        provider=KoreanCTCProvider(config,allow_download=args.allow_model_download)
        print(json.dumps(provider.metadata,ensure_ascii=True));return
    paths=[args.timeline.resolve(),args.debug_timeline.resolve()]
    original=[json.loads(p.read_text(encoding='utf-8')) for p in paths]
    full,cache=align_timeline(original[0],args.audio,config,allow_download=args.allow_model_download,cache_path=args.cache)
    debug=inherit_debug(full,original[1]);assert_invariant(original[0],full);assert_invariant(original[1],debug)
    report,failures,inspection=alignment_report(full)
    lookup={w['id']:w for s in full['segments'] for w in s['words']};shared=0
    offset=debug['metadata']['debug_clip']['source_start']
    for segment in debug['segments']:
        for word in segment['words']:
            restored=deepcopy(word['units'])
            for unit in restored:
                if unit['start'] is not None:unit['start']+=offset;unit['end']+=offset
            for a,b in zip(restored,lookup[word['id']]['units']):
                for key in a:
                    if key in ('start','end') and a[key] is not None:
                        if abs(a[key]-b[key])>1e-9:raise ValueError('Debug unit timing mismatch')
                    elif a[key]!=b[key]:raise ValueError('Debug unit metadata mismatch')
            shared+=1
    report['full_debug_consistency']={'passed':True,'shared_words':shared,'independent_debug_alignment':False}
    report['invariance']={key:'PASS' for key in ('transcript','segment_timing','word_timing','global_gaps','continuous_F0','pitch_normalization','RMS','durations','duration_proxy','extension','emphasis','pause','colors','weights','markers')}
    archive=ROOT/'data/validation/milestone_6_pre_alignment_archive'
    originals={archive/p.name:p.read_bytes() for p in paths if not (archive/p.name).exists()}
    if originals: atomic_batch(originals)
    report['archive']=str(archive.relative_to(ROOT));report['cache']=str(args.cache.resolve().relative_to(ROOT))
    report['protected_audio_f0_hashes']={str(p.relative_to(ROOT)):file_hash(p) for p in (ROOT/'data/audio/speech_full.wav',ROOT/'data/audio/speech_debug.wav',ROOT/'data/processed/speech_full_f0_track.npz')}
    review={'version':'milestone_6','dataset_id':cache['payload_sha256'],'source_audio':'../data/audio/speech_full.wav','samples':inspection,
            'question':'음절 경계가 실제 발화와 대체로 맞습니까?',
            'options':['매우 잘 맞음','대체로 맞음','일부 경계가 부정확함','대부분 부정확함','판단하기 어려움'],
            'manual_validation_completed':False}
    validation=ROOT/'data/validation'
    markdown='# Milestone 6 Korean syllable alignment\n\nALIGNMENT TOOLING: real-model run completed. MANUAL ALIGNMENT VALIDATION: pending; no human judgments generated.\n\n'+ '\n'.join(report['warnings'])+'\n\n```json\n'+json.dumps(report,ensure_ascii=False,indent=2)+'\n```\n'
    payloads={paths[0]:encoded(full),paths[1]:encoded(debug),args.cache.resolve():encoded(cache),
              validation/'milestone_6_alignment_report.json':encoded(report),validation/'milestone_6_alignment_report.md':markdown.encode('utf-8'),
              validation/'milestone_6_alignment_failures.json':encoded(failures),validation/'milestone_6_inspection_set.json':encoded(review)}
    atomic_batch(payloads)
    print(json.dumps({'totals':report['totals'],'timing_quality':report['timing_quality'],'warnings':report['warnings'],'inspection_words':len(inspection)},ensure_ascii=True),flush=True)


if __name__=='__main__':main()
