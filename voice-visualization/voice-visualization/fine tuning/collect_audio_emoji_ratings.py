"""Validate exported human self-reports; preserve groups, none and unevaluable."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import math
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parent
DEVICES={'none','hearing_aid','cochlear_implant','both','other','prefer_not_to_say'}


def validate_export(data,study,private_batches):
    if data.get('schema_version')!=1 or data.get('study_id')!=study['study_id'] or data.get('condition')!=study['condition']:
        raise ValueError('Study/schema/condition mismatch')
    if data.get('response_provenance')!='human_self_report' or data.get('consent') is not True:
        raise ValueError('Missing human self-report provenance or consent')
    if data.get('group') not in ('general','dhh') or data.get('hearing_device') not in DEVICES:
        raise ValueError('Invalid group/device')
    code=data.get('rater_code','')
    if not isinstance(code,str) or not re.fullmatch(r'[A-Za-z0-9_-]{3,32}',code):
        raise ValueError('Invalid participant code')
    code=code.upper()
    batch=next((b for b in private_batches if b['id']==data.get('batch_id')),None)
    if not batch: raise ValueError('Unknown batch')
    trials={t['trial_id']:t for t in batch['trials']}; seen=set(); valid=[]
    ids={e['id'] for e in study['emojis']}
    responses=data.get('responses')
    if not isinstance(responses,list): raise ValueError('responses must be a list')
    for r in responses:
        tid=r.get('trial_id'); expected=trials.get(tid)
        if not expected or tid in seen or r.get('item_id')!=expected['item_id']:
            raise ValueError('Unknown/duplicate trial or wrong audio item')
        seen.add(tid)
        for key in ['play_count','ended_count','response_ms']:
            v=r.get(key)
            if type(v) is not int or v<0: raise ValueError('Invalid reported playback/time')
        if r['status']=='rated':
            ratings=r.get('ratings'); choice=r.get('choice')
            if not isinstance(ratings,dict) or set(ratings)!=ids or any(type(v) is not int or not 0<=v<=3 for v in ratings.values()):
                raise ValueError('Expected eight ordinal suitability ratings 0..3')
            if choice not in ids|{'none'} or r['ended_count']<1 or r['play_count']<1:
                raise ValueError('Invalid best choice or incomplete client-reported playback')
            if choice=='none' and any(ratings.values()): raise ValueError('None requires all eight ratings zero')
            if choice!='none' and (ratings[choice]<=0 or ratings[choice]!=max(ratings.values())):
                raise ValueError('Best choice must have a maximum positive rating')
            if r.get('reason') is not None: raise ValueError('Rated response cannot have skip reason')
        elif r['status']=='unevaluable':
            if r.get('reason') not in {'cannot_hear','audio_problem','cannot_judge'}:
                raise ValueError('Missing unevaluable reason')
            if r.get('ratings') is not None or r.get('choice') is not None:
                raise ValueError('Unevaluable must not become none or neutral')
        else: raise ValueError('Unknown response status')
        valid.append(dict(**r,is_repeat=expected['is_repeat'],repeat_of=expected.get('repeat_of')))
    return code,valid


def aggregate(exports,study,batches):
    seen={}; assignments={}; responses={}; duplicate_files=0
    for data in exports:
        code,rows=validate_export(data,study,batches)
        assignment=(data['group'],data['batch_id'])
        if code in assignments and assignments[code]!=assignment:
            raise ValueError('One participant code cannot occupy multiple batches or groups')
        assignments[code]=assignment
        owner=seen.get(assignment)
        if owner is not None and owner!=code:
            raise ValueError('Batch occupied by different participant codes; resolve assignment before aggregation')
        seen[assignment]=code
        pid=hashlib.sha256(code.encode()).hexdigest()
        added=0
        for row in rows:
            key=(pid,row['trial_id'])
            record=dict(**row,participant_hash=pid,group=data['group'],batch_id=data['batch_id'],hearing_device=data['hearing_device'])
            if key in responses:
                if responses[key]!=record: raise ValueError('Conflicting re-exported answer for the same participant/trial')
                continue
            responses[key]=record; added+=1
        if added==0: duplicate_files+=1
    primary=defaultdict(list); repeats=[]
    for r in responses.values():
        if r['is_repeat']: repeats.append(r)
        else: primary[(r['group'],r['item_id'])].append(r)
    ids=[e['id'] for e in study['emojis']]; targets=[]
    for group in ['general','dhh']:
        for item in study['items']:
            rows=primary[(group,item['id'])]; rated=[r for r in rows if r['status']=='rated']; choices=Counter(r['choice'] for r in rated)
            n=len(rated); nn=n-choices['none']
            targets.append(dict(study_id=study['study_id'],group=group,item_id=item['id'],
                n_unique_participant_codes=len(rows),n_evaluable=n,n_unevaluable=len(rows)-n,
                unevaluable_reasons=dict(Counter(r['reason'] for r in rows if r['status']=='unevaluable')),
                choice_counts={eid:choices[eid] for eid in ids+['none']},
                choice_distribution_with_none={eid:choices[eid]/n for eid in ids+['none']} if n else None,
                emoji_conditional_distribution={eid:choices[eid]/nn for eid in ids} if nn else None,
                none_rate=choices['none']/n if n else None,
                mean_ordinal_suitability={eid:sum(r['ratings'][eid] for r in rated)/n for eid in ids} if n else None,
                minimum_5_evaluable_codes_reached=n>=5,
                provenance='Human self-reported exports; codes do not authenticate unique real-world people.'))
    repeat_compared=repeat_matches=0
    for r in repeats:
        original=responses.get((r['participant_hash'],r['repeat_of']))
        if original and original['status']=='rated' and r['status']=='rated':
            repeat_compared+=1; repeat_matches+=original['choice']==r['choice']
    summary=dict(study_id=study['study_id'],participant_codes=len(assignments),
        by_group={g:sum(a[0]==g for a in assignments.values()) for g in ['general','dhh']},
        primary_responses=sum(len(v) for v in primary.values()),repeat_responses=len(repeats),
        evaluable_primary=sum(t['n_evaluable'] for t in targets),
        unevaluable_primary=sum(t['n_unevaluable'] for t in targets),
        duplicate_or_empty_exports=duplicate_files,
        repeat_evaluable_pairs=repeat_compared,repeat_exact_choice_agreement=repeat_matches/repeat_compared if repeat_compared else None,
        group_item_cells_with_5_evaluable=sum(t['minimum_5_evaluable_codes_reached'] for t in targets),
        total_group_item_cells=len(targets),
        groups_merged=False,actual_identity_verified=False,
        quality_policy='Repeat disagreements are reported, not automatically discarded. None, unevaluable and neutral are distinct.')
    return targets,list(responses.values()),summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,default=ROOT/'results/audio-emoji-suitability-2026-10-15')
    parser.add_argument('--responses',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args(); root=args.study
    responses=args.responses or root/'responses'; output=args.output or root/'aggregated'
    study=json.loads((root/'public/study.json').read_text(encoding='utf-8'))
    batches=json.loads((root/'assignment_key.json').read_text(encoding='utf-8'))
    paths=sorted(responses.glob('*.json'))
    exports=[json.loads(p.read_text(encoding='utf-8-sig')) for p in paths]
    targets,records,summary=aggregate(exports,study,batches)
    output.mkdir(parents=True,exist_ok=True)
    summary['response_files_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (output/'collection_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    for name,data in [('group_item_targets.jsonl',targets),('validated_responses.jsonl',records)]:
        (output/name).write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in data),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=True,indent=2))


if __name__=='__main__': main()
