"""Generate corrected PCM review assets; never touch production or old review files."""
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import soundfile as sf
import numpy as np
import struct
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.alignment_playback import VERSION, local_time, validate_review
from backend.syllable_alignment import digest, file_hash
from scripts.prepare_alignment_validation import OUT, read, verify_production
from scripts.migrate_continuous_f0 import atomic_batch, encoded


def pcm_wav_bytes(samples,sr):
    """Deterministic IEEE FLOAT PCM container; no timestamp-bearing PEAK chunk."""
    channels=samples.shape[1];raw=samples.astype('<f4').tobytes()
    return (b'RIFF'+struct.pack('<I',48+len(raw))+b'WAVEfmt '+struct.pack('<IHHIIHH',16,3,channels,sr,sr*channels*4,channels*4,32)
            +b'fact'+struct.pack('<II',4,len(samples))+b'data'+struct.pack('<I',len(raw))+raw)


def main():
    manifest=read(OUT/'milestone_6_5_baseline_manifest.json');verify_production(manifest)
    reproduction=read(OUT/'milestone_6_5_playback_reproduction.json')
    if not reproduction['bug_reproduced']:raise ValueError('Reproduce native source-position error before fixing')
    old=read(OUT/'milestone_6_5_review_set.json');review=deepcopy(old)
    source_path=ROOT/'data/audio/speech_full.wav';source,sr=sf.read(source_path,dtype='float32',always_2d=True)
    review.update(version=VERSION,playback_model='pcm_review_clips',supersedes=old['version'],previous_dataset_id=old['dataset_id'],
                  source={'path':'data/audio/speech_full.wav','sha256':file_hash(source_path),'sample_rate':sr,'channels':source.shape[1],
                          'format_detected':sf.info(source_path).format,'timeline_sha256':file_hash(ROOT/'data/processed/speech_full_timeline.json')},
                  manual_playback_spot_checks='PENDING actual human listening; automated PCM mapping is separate',human_review_resumed=False)
    review.pop('source_audio',None);payloads={}
    for event in review['samples']:
        first=max(0,math.floor(math.nextafter(event['context_start']*sr,-math.inf)));last=min(len(source),math.ceil(math.nextafter(event['context_end']*sr,math.inf)))
        origin=first/sr;path='data/validation/milestone_6_5r_clips/'+event['word_id']+'.wav'
        # Preserve byte-identical valid existing clips so rerunning preparation
        # cannot reset corrected answers solely because WAV metadata changed.
        contents=None;existing=ROOT/path
        if existing.exists():
            info=sf.info(existing);actual,actual_sr=sf.read(existing,dtype='float32',always_2d=True)
            if info.format=='WAV' and info.subtype=='FLOAT' and actual_sr==sr and np.array_equal(actual,source[first:last]):contents=existing.read_bytes()
        if contents is None:contents=pcm_wav_bytes(source[first:last],sr)
        import hashlib
        event.update(canonical_id=event['word_id'],review_event_id=VERSION+':'+event['word_id'],coordinate_system='full_recording_absolute',
                     audio={'path':path,'src':'../'+path,'sha256':hashlib.sha256(contents).hexdigest(),'coordinate_system':'clip_local',
                            'source_start_abs':origin,'source_end_abs':last/sr,'source_start_frame':first,'source_end_frame':last})
        for prefix,a,b in [('word',event['start'],event['end']),('context',event['context_start'],event['context_end'])]:
            event[prefix+'_local_start']=local_time(a,origin);event[prefix+'_local_end']=local_time(b,origin)
        for unit in event['units']:
            for prefix in ('candidate','accepted'):
                unit[prefix+'_local_start']=local_time(unit[prefix+'_start'],origin);unit[prefix+'_local_end']=local_time(unit[prefix+'_end'],origin)
        payloads[ROOT/path]=contents
    review['dataset_id']=digest({'version':VERSION,'source':review['source'],'samples':review['samples'],'previous_dataset_id':old['dataset_id']})
    old_paths=[OUT/'milestone_6_5_review_set.json']+sorted(p for p in OUT.glob('milestone_6_5*annotations*.json') if p.name.startswith('milestone_6_5_'))
    superseded={'version':'milestone_6_5A','invalid_review_version':'milestone_6_5','replacement_version':VERSION,
                'reason':'Native compressed-audio seeking played source samples about 2.4–2.6 seconds before the requested canonical time; previous annotations cannot be human-validation evidence.',
                'preserved_files':{p.relative_to(ROOT).as_posix():file_hash(p) for p in old_paths},
                'all_previous_browser_answers_invalid':True,'old_answers_migrated':False}
    payloads[OUT/'milestone_6_5r_review_set.json']=encoded(review)
    payloads[OUT/'milestone_6_5_superseded.json']=encoded(superseded)
    verify_production(manifest);atomic_batch(payloads)
    integrity=validate_review(review,read(ROOT/'data/processed/speech_full_timeline.json'),ROOT)
    atomic_batch({OUT/'milestone_6_5r_integrity.json':encoded(integrity)})
    verify_production(manifest)
    print(json.dumps({'same_50_words': [s['word_id'] for s in old['samples']]==[s['word_id'] for s in review['samples']],
                      'integrity':integrity['status'],'checked':integrity['checked'],'version':VERSION,'production_unchanged':True}))


if __name__=='__main__':main()
