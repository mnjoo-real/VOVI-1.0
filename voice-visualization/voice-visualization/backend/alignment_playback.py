"""Explicit source/clip coordinates for corrected review tooling only."""
from pathlib import Path
import numpy as np
import soundfile as sf
from backend.syllable_alignment import file_hash

VERSION='milestone_6_5r'


def local_time(absolute, origin):
    return None if absolute is None else absolute-origin


def validate_review(review, timeline, root, *, check_audio=True):
    """Fail closed on canonical, coordinate, provenance or PCM-content mismatch."""
    root=Path(root)
    if review.get('version') != VERSION:raise ValueError('Superseded/unknown human review version')
    if review.get('playback_model') != 'pcm_review_clips':raise ValueError('Mixed playback coordinate model')
    source_path=root/review['source']['path']
    if review['source']['path']!='data/audio/speech_full.wav':raise ValueError('Incorrect canonical source audio path')
    if file_hash(source_path)!=review['source']['sha256']:raise ValueError('Source audio identity mismatch')
    if file_hash(root/'data/processed/speech_full_timeline.json')!=review['source']['timeline_sha256']:raise ValueError('Canonical timeline identity mismatch')
    words={w['id']:w for s in timeline['segments'] for w in s['words']}
    source=None;sr=review['source']['sample_rate'];channels=review['source']['channels']
    if check_audio:
        source,actual_sr=sf.read(source_path,dtype='float32',always_2d=True)
        if actual_sr!=sr or source.shape[1]!=channels:raise ValueError('Source decoding metadata mismatch')
    seen=set();records=[]
    for event in review['samples']:
        cid=event['canonical_id']
        if cid in seen or cid not in words or event['word_id']!=cid:raise ValueError('Canonical event ID mismatch')
        seen.add(cid);word=words[cid]
        if event['text']!=word['text'] or event['start']!=word['start'] or event['end']!=word['end']:raise ValueError('Canonical ID/text/timing mismatch: '+cid)
        if event['coordinate_system']!='full_recording_absolute':raise ValueError('Mixed event coordinates')
        clip=event['audio'];origin=clip['source_start_abs'];stop=clip['source_end_abs']
        if clip['coordinate_system']!='clip_local' or origin!=clip['source_start_frame']/sr or stop!=clip['source_end_frame']/sr:raise ValueError('Clip origin conversion mismatch')
        if not (0<=origin<=event['context_start']<=word['start']<=word['end']<=event['context_end']<=stop<=timeline['audio']['duration']+1/sr):raise ValueError('Context/source bounds do not contain target')
        for prefix,a,b in [('word',word['start'],word['end']),('context',event['context_start'],event['context_end'])]:
            if event[prefix+'_local_start']!=local_time(a,origin) or event[prefix+'_local_end']!=local_time(b,origin):raise ValueError('Missing/double rebasing: '+cid)
        expected={u['id']:u for u in word['units'] if u['unit_type']=='hangul_syllable'}
        if {u['unit_id'] for u in event['units']}!=set(expected):raise ValueError('Wrong canonical syllable set')
        for unit in event['units']:
            original=expected[unit['unit_id']];diag=original['alignment'].get('diagnostics',{})
            if unit['word_id']!=cid or unit['syllable_text']!=original['text']:raise ValueError('Syllable belongs to another event')
            for kind in ('candidate','accepted'):
                a=diag.get('candidate_start',original['start']) if kind=='candidate' else original['start']
                b=diag.get('candidate_end',original['end']) if kind=='candidate' else original['end']
                if unit[kind+'_start']!=a or unit[kind+'_end']!=b:raise ValueError('Candidate/accepted interval mismatch')
                if unit[kind+'_local_start']!=local_time(a,origin) or unit[kind+'_local_end']!=local_time(b,origin):raise ValueError('Syllable transform mismatch')
                if a is not None and not (origin<=a<b<=stop):raise ValueError('Syllable outside active clip')
        path=(root/clip['path']).resolve()
        if not path.is_relative_to((root/'data/validation/milestone_6_5r_clips').resolve()):raise ValueError('Unexpected review source path')
        if file_hash(path)!=clip['sha256']:raise ValueError('Review clip identity mismatch')
        info=sf.info(path)
        if info.format!='WAV' or info.subtype!='FLOAT' or info.samplerate!=sr or info.channels!=channels or info.frames!=clip['source_end_frame']-clip['source_start_frame']:raise ValueError('Review source is not exact PCM WAV')
        if clip['src']!='../'+clip['path']:raise ValueError('Browser audio URL mismatch')
        if check_audio:
            actual,_=sf.read(path,dtype='float32',always_2d=True)
            if not np.array_equal(actual,source[clip['source_start_frame']:clip['source_end_frame']]):raise ValueError('Clip samples do not match source offset')
        records.append({'canonical_id':cid,'text':word['text'],'word_abs':[word['start'],word['end']],
                        'word_local':[event['word_local_start'],event['word_local_end']],
                        'context_abs':[event['context_start'],event['context_end']],
                        'context_local':[event['context_local_start'],event['context_local_end']],
                        'clip_source_origin_abs':origin,'audio_src':clip['src'],'all_coordinates_and_source_samples':'PASS',
                        'word_playable':word['end']>word['start']})
    return {'version':VERSION,'status':'PASS','checked':len(records),'sample_exact_audio_check':check_audio,'events':records}
