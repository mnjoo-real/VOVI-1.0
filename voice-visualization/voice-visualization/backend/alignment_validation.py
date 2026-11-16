"""Milestone 6.5 read-only diagnostics and counterfactual eligibility, never production policy."""
from collections import Counter, defaultdict
from copy import deepcopy
import math
import unicodedata
import numpy as np
from backend.syllable_alignment import digest

EPS = 1e-9
QUESTIONS = {
    'accepted_quality': {'question':'음절 경계가 실제 발화와 대체로 맞습니까?',
                         'options':{'very_good':'매우 잘 맞음','mostly_good':'대체로 맞음','partially_inaccurate':'일부 경계가 부정확함','mostly_inaccurate':'대부분 부정확함','cannot_judge':'판단하기 어려움'}},
    'short_quality': {'question':'40 ms 미만으로 정렬된 음절이 실제로 독립된 음절 구간으로 들립니까?',
                      'options':{'yes':'예','partly_plausible':'어느 정도 타당함','no':'아니오','cannot_judge':'판단하기 어려움'}},
    'boundary_quality': {'question':'현재 word timestamp를 벗어나지만, CTC가 제안한 음절 경계 자체는 실제 발화와 맞아 보입니까?',
                         'options':{'ctc_preferred':'CTC 경계가 더 타당함','word_preferred':'기존 word boundary가 더 타당함','both_imperfect':'둘 다 일부 부정확함','cannot_judge':'판단하기 어려움'}},
    'low_posterior_quality': {'question':'모델 신뢰도가 낮게 나온 이 음절 위치를 실제 음성에서 식별할 수 있습니까?',
                              'options':{'identifiable':'명확히 식별 가능','partly_identifiable':'어느 정도 식별 가능','not_identifiable':'거의 식별 불가','cannot_judge':'판단하기 어려움'}},
    'partial_quality': {'question':'정렬된 음절들만 보았을 때 경계는 타당합니까?',
                        'options':{'yes':'예','mostly_yes':'대체로 그렇다','no':'아니오','cannot_judge':'판단하기 어려움'}},
}


def percentile(values):
    values=[v for v in values if v is not None and math.isfinite(v)]
    if not values:return {'count':0,**{k:None for k in ('min','Q10','Q25','median','Q75','Q90','max')}}
    return {'count':len(values),**{k:float(np.quantile(values,q)) for k,q in zip(('min','Q10','Q25','median','Q75','Q90','max'),(0,.1,.25,.5,.75,.9,1))}}


def magnitude_bin(ms):
    if ms <= 100+EPS:return '80-100ms'
    if ms <= 150+EPS:return '100-150ms'
    if ms <= 200+EPS:return '150-200ms'
    if ms <= 300+EPS:return '200-300ms'
    return '>300ms'


def diagnostics(full, cache, config):
    words=[(s,w) for s in full['segments'] for w in s['words']]
    chunks={r['segment_id']:r for r in cache['mappings']}
    result=[]
    for index,(segment,word) in enumerate(words):
        previous=words[index-1][1] if index else None; following=words[index+1][1] if index+1<len(words) else None
        hangul=[u for u in word['units'] if u['unit_type']=='hangul_syllable']; chunk=chunks[segment['id']]
        mapping={r['unit_id']:r for r in chunk['mapping'] if r.get('unit_id')}
        aligned_count=sum(u['alignment']['status']=='aligned' for u in hangul)
        state='fully_aligned' if hangul and aligned_count==len(hangul) else 'partial' if aligned_count else 'unaligned'
        for syllable_index,unit in enumerate(hangul):
            alignment=unit['alignment']; details=alignment.get('diagnostics',{})
            start=details.get('candidate_start',unit['start']);end=details.get('candidate_end',unit['end'])
            score=details.get('candidate_score',alignment.get('score'));status=alignment['status']; reason=alignment.get('reason')
            valid=all(isinstance(v,(int,float)) and math.isfinite(v) for v in (start,end)) and end>start if start is not None and end is not None else False
            before=max(0,word['start']-start)*1000 if valid else None;after=max(0,end-word['end'])*1000 if valid else None
            deviation=max(before,after) if valid else None;duration=end-start if valid else None
            short=duration is not None and duration<config['short_ms']/1000-EPS
            neighbor=[]
            for side,adjacent in [('previous',previous),('next',following)]:
                if adjacent and valid:
                    overlap=max(0,min(end,adjacent['end'])-max(start,adjacent['start']))
                    if overlap>full['metadata']['syllable_alignment']['config']['overlap_epsilon_ms']/1000+EPS:
                        neighbor.append({'side':side,'word_id':adjacent['id'],'text':adjacent['text'],
                                         'start':adjacent['start'],'end':adjacent['end'],'overlap_ms':overlap*1000})
            secondary=[]
            if short:secondary.append('short_interval')
            if valid and deviation>80+EPS:secondary.append('beyond_baseline_tolerance')
            if score is not None and score<full['metadata']['syllable_alignment']['config']['minimum_token_posterior']:secondary.append('low_posterior')
            if neighbor:secondary.append('neighbor_conflict')
            if valid and (start<segment['start']-EPS or end>segment['end']+EPS):secondary.append('outside_segment')
            if valid and duration*1000>config['extreme_duration_ms']:secondary.append('extreme_duration')
            if status=='aligned':primary='aligned_short' if short else 'aligned_boundary_near' if deviation>=config['boundary_near_ms']-EPS else 'aligned_clean'
            else:primary={'outside_word_tolerance':'boundary_deviation','low_target_posterior':'low_posterior','unsupported_dictionary':'unsupported_token','chunk_alignment_failure':'missing_path'}.get(reason,'mapping_failure' if reason and 'mapping' in reason else 'other')
            subtype=None
            subtypes=[]
            if primary=='boundary_deviation':
                side='both_sides' if before>EPS and after>EPS else 'start_before_word' if before>EPS else 'end_after_word' if after>EPS else 'other'
                subtypes=[side]+(['neighbor_conflict'] if neighbor else [])+(['extreme_duration'] if 'extreme_duration' in secondary else [])
                subtype='neighbor_conflict' if neighbor else 'extreme_duration' if 'extreme_duration' in secondary else side
            result.append({'unit_id':unit['id'],'word_id':word['id'],'word_text':word['text'],'syllable_text':unit['text'],
                           'syllable_index':syllable_index,'canonical_position':unit['canonical_position'],'word_start':word['start'],'word_end':word['end'],
                           'word_duration':word['end']-word['start'],'word_syllable_count':len(hangul),'word_alignment_state':state,
                           'candidate_start':start,'candidate_end':end,'candidate_duration':duration,'accepted_start':unit['start'],'accepted_end':unit['end'],
                           'alignment_status':status,'score':score,'deviation_before_ms':before,'deviation_after_ms':after,'deviation_ms':deviation,
                           'segment_deviation_before_ms':max(0,segment['start']-start)*1000 if valid else None,
                           'segment_deviation_after_ms':max(0,end-segment['end'])*1000 if valid else None,
                           'shorter_than_40ms':short,'failure_reason':reason,'primary_class':primary,'secondary_reasons':secondary,
                           'boundary_subtype':subtype,'boundary_subtypes_all':subtypes,'deviation_bin':magnitude_bin(deviation) if primary=='boundary_deviation' else None,
                           'chunk_id':segment['id'],'segment_start':segment['start'],'segment_end':segment['end'],
                           'chunk_start':chunk['window_start'],'chunk_end':chunk['window_end'],'context_padding_ms':chunk['requested_padding_ms'],
                           'token_mapping':deepcopy(mapping.get(unit['id'])),'neighbor_conflicts':neighbor,
                           'previous_word':{k:previous[k] for k in ('id','text','start','end')} if previous else None,
                           'next_word':{k:following[k] for k in ('id','text','start','end')} if following else None,
                           'neighboring_syllable_durations':[u['end']-u['start'] if u['start'] is not None else None for u in hangul[max(0,syllable_index-1):syllable_index+2]],
                           'manual_review_status':'not_reviewed'})
    return result


def evaluate_policy(rows, *, tolerance_ms=80, threshold=.01, soft=False, baseline=False, epsilon_ms=1):
    """Counterfactual timestamps are existing measured candidates only.

    Exact saved baseline is preserved. Every newly eligible unit is subject to
    structural and neighboring-word checks even for the hard-tolerance grid.
    Soft policy additionally requires the candidate inside its canonical segment.
    """
    accepted={r['unit_id'] for r in rows if r['alignment_status']=='aligned'} if baseline else set()
    candidates=[];rejections=Counter()
    for r in rows:
        a,b,s=r['candidate_start'],r['candidate_end'],r['score']
        valid=all(isinstance(v,(int,float)) and math.isfinite(v) for v in (a,b,s)) and b>a if a is not None and b is not None and s is not None else False
        if not valid or not r.get('token_mapping',{}).get('token_positions'):rejections['missing_mapping_or_path']+=1;continue
        if s<threshold:rejections['low_posterior']+=1;continue
        if r['deviation_ms']>tolerance_ms+EPS:rejections['outside_tolerance']+=1;continue
        if a<r['chunk_start']-EPS or b>r['chunk_end']+EPS:rejections['outside_chunk']+=1;continue
        if soft and (a<r['segment_start']-EPS or b>r['segment_end']+EPS):rejections['outside_segment']+=1;continue
        # Preserve production-aligned units under the unchanged threshold/bounds;
        # apply neighbor safety to every proposed addition, not retrospectively
        # pretend baseline accepted units were subject to this stricter rule.
        if r['alignment_status']!='aligned' and r['neighbor_conflicts']:
            rejections['neighbor_conflict']+=1;continue
        candidates.append(r)
    if not baseline:
        # Protect existing eligible baseline units before adding candidates.
        # A newly admitted unit cannot displace a later accepted syllable.
        accepted={r['unit_id'] for r in candidates if r['alignment_status']=='aligned'}
        positions={r['unit_id']:i for i,r in enumerate(rows)}
        for r in candidates:
            if r['unit_id'] in accepted:continue
            earlier=[x for x in rows if x['unit_id'] in accepted and positions[x['unit_id']]<positions[r['unit_id']]]
            later=[x for x in rows if x['unit_id'] in accepted and positions[x['unit_id']]>positions[r['unit_id']]]
            previous=earlier[-1] if earlier else None;following=later[0] if later else None
            if (previous and r['candidate_start']<previous['candidate_end']-epsilon_ms/1000-EPS) or (following and r['candidate_end']>following['candidate_start']+epsilon_ms/1000+EPS):
                rejections['non_monotonic_or_overlap']+=1;continue
            accepted.add(r['unit_id'])
    chosen=[r for r in rows if r['unit_id'] in accepted]
    overlap=0;monotonic=0;previous=None
    for r in chosen:
        if previous:
            overlap+=r['candidate_start']<previous['candidate_end']-epsilon_ms/1000-EPS
            monotonic+=r['candidate_start']<previous['candidate_start']-epsilon_ms/1000-EPS
        previous=r
    base_ids={r['unit_id'] for r in rows if r['alignment_status']=='aligned'}
    additions=[r for r in chosen if r['unit_id'] not in base_ids]
    by_word=defaultdict(list)
    for r in rows:by_word[r['word_id']].append(r)
    word_counts=Counter('fully_aligned' if all(r['unit_id'] in accepted for r in rs) else 'partial' if any(r['unit_id'] in accepted for r in rs) else 'unaligned' for rs in by_word.values())
    return {'policy':'baseline_80ms' if baseline else f'{"soft" if soft else "hard"}_{tolerance_ms}ms_p{threshold}',
            'region_constraint':'canonical_segment' if soft else 'padded_chunk',
            'neighbor_rule':'Reference-word overlap > epsilon blocks additions; baseline conflicts are retained/reported, not treated as acoustic ground truth',
            'tolerance_ms':tolerance_ms,'posterior_threshold':threshold,'diagnostic_only':True,
            'aligned_syllables':len(accepted),'coverage_percentage':100*len(accepted)/len(rows),
            'newly_eligible_syllables':len(additions),'lost_baseline_syllables':len(base_ids-accepted),
            'newly_eligible_words':len({r['word_id'] for r in additions}), 'word_counts':dict(word_counts),
            'boundary_deviations':sum(r['deviation_ms']>80+EPS for r in chosen),
            'structural_violations':monotonic,'overlaps':overlap,
            'neighbor_conflicts':sum(bool(r['neighbor_conflicts']) for r in chosen),
            'new_neighbor_conflicts':sum(bool(r['neighbor_conflicts']) for r in additions),
            'rejection_counts':dict(rejections),'accepted_ids':sorted(accepted),'newly_eligible_units':deepcopy(additions),
            'human_reviewed_plausible_percentage':None,'genuine_recovery_confirmed':False}


def summarize(rows, config):
    accepted=[r for r in rows if r['alignment_status']=='aligned'];boundary=[r for r in rows if r['primary_class']=='boundary_deviation']
    low=[r for r in rows if r['primary_class']=='low_posterior'];short=[r for r in accepted if r['shorter_than_40ms']]
    bins=Counter('<20ms' if r['candidate_duration']<.02-EPS else '20-30ms' if r['candidate_duration']<.03-EPS else '30-40ms' for r in short)
    return {'baseline':{'expected':len(rows),'aligned':len(accepted),'unaligned':len(rows)-len(accepted),'coverage_percentage':100*len(accepted)/len(rows)},
            'taxonomy':dict(Counter(r['primary_class'] for r in rows)),
            'boundary_magnitude_bins':{b:sum(r['deviation_bin']==b for r in boundary) for b in ('80-100ms','100-150ms','150-200ms','200-300ms','>300ms')},
            'boundary_subtypes':dict(Counter(r['boundary_subtype'] for r in boundary)),
            'boundary_subtypes_secondary':dict(Counter(s for r in boundary for s in r['boundary_subtypes_all'])),
            'posterior_distributions':{'accepted':percentile([r['score'] for r in accepted]),'boundary_rejected':percentile([r['score'] for r in boundary]),'low_posterior_failures':percentile([r['score'] for r in low])},
            'short_units':{'count':len(short),'duration_bins':{b:bins[b] for b in ('<20ms','20-30ms','30-40ms')},
                           'duration_distribution':percentile([r['candidate_duration'] for r in short]),'records':short,
                           'extremely_short_ids':[r['unit_id'] for r in short if r['candidate_duration']<.02-EPS]},
            'tolerance_sensitivity':[evaluate_policy(rows,tolerance_ms=t,baseline=(t==80)) for t in config['tolerances_ms']],
            'soft_boundary_experiments':[evaluate_policy(rows,tolerance_ms=t,soft=True) for t in config['soft_max_deviations_ms']],
            'posterior_sensitivity':[evaluate_policy(rows,threshold=p,baseline=(p==.01)) for p in config['posterior_thresholds']]}


def review_set(full, rows, config):
    by_word=defaultdict(list)
    for r in rows:by_word[r['word_id']].append(r)
    flags={}
    for word_id,rs in by_word.items():
        flags[word_id]=[key for key,yes in {
            'accepted_normal':rs[0]['word_alignment_state']=='fully_aligned' and all(r['primary_class']=='aligned_clean' and not r['neighbor_conflicts'] for r in rs),
            'accepted_short':any(r['alignment_status']=='aligned' and r['shorter_than_40ms'] for r in rs),
            'accepted_boundary_near':any(r['primary_class']=='aligned_boundary_near' for r in rs),
            'rejected_80_150ms':any(r['primary_class']=='boundary_deviation' and 80<r['deviation_ms']<=150+EPS for r in rs),
            'rejected_over_150ms':any(r['primary_class']=='boundary_deviation' and r['deviation_ms']>150+EPS for r in rs),
            'low_posterior':any(r['primary_class']=='low_posterior' for r in rs),
            'partial_word':rs[0]['word_alignment_state']=='partial',
            'unaligned_word':rs[0]['word_alignment_state']=='unaligned'}.items() if yes]
    selected=[];seen=set()
    for category,quota in config['review_quotas'].items():
        existing=sum(category in flags[w] for w in selected)
        pool=sorted((w for w in by_word if category in flags[w] and w not in seen),key=lambda w:(digest([category,w]),w))
        for word_id in pool[:max(0,quota-existing)]:selected.append(word_id);seen.add(word_id)
    # Explicit duration/syllable strata in addition to the required failure quotas.
    for count in (1,2,3,4):
        if not any(min(4,by_word[w][0]['word_syllable_count'])==count for w in selected):
            pool=[w for w in by_word if min(4,by_word[w][0]['word_syllable_count'])==count and w not in seen]
            if pool:selected.append(pool[0]);seen.add(pool[0])
    for pool in (sorted(by_word,key=lambda w:by_word[w][0]['word_duration']),sorted(by_word,key=lambda w:by_word[w][0]['word_duration'],reverse=True)):
        for word_id in pool[:3]:
            if word_id not in seen:selected.append(word_id);seen.add(word_id)
    for word_id in sorted(by_word,key=lambda w:digest(w)):
        if len(selected)>=config['review_words']:break
        if word_id not in seen:selected.append(word_id);seen.add(word_id)
    if len(selected)>55:raise ValueError('Review quotas require more than 55 unique words; adjust transparently')
    samples=[]
    for word_id in selected:
        rs=by_word[word_id];r=rs[0];categories=flags[word_id]
        questions=[]
        if any(x['alignment_status']=='aligned' for x in rs):questions.append('accepted_quality')
        if any(x['shorter_than_40ms'] for x in rs):questions.append('short_quality')
        if any(x['primary_class']=='boundary_deviation' for x in rs):questions.append('boundary_quality')
        if any(x['primary_class']=='low_posterior' for x in rs):questions.append('low_posterior_quality')
        if r['word_alignment_state']=='partial':questions.append('partial_quality')
        # Whole-word judgments supplemented by explicit per-unit candidate judgments
        # for recovery decisions, so a favorable word does not label all its units.
        recovery=[x['unit_id'] for x in rs if x['primary_class'] in ('boundary_deviation','low_posterior')]
        starts=[x['candidate_start'] for x in rs if x['candidate_start'] is not None];ends=[x['candidate_end'] for x in rs if x['candidate_end'] is not None]
        samples.append({'word_id':word_id,'text':r['word_text'],'start':r['word_start'],'end':r['word_end'],
                        'categories':categories,'question_keys':questions,'recovery_unit_ids':recovery,'units':deepcopy(rs),
                        'context_start':max(0,min([r['word_start']]+starts)-.6),
                        'context_end':min(full['audio']['duration'],max([r['word_end']]+ends)+.6)})
    dataset=digest({'rows':rows,'selected':selected,'config':config})
    return {'version':'milestone_6_5','dataset_id':dataset,'source_audio':'../data/audio/speech_full.wav',
            'samples':samples,'questions':QUESTIONS,'decision_rules':config['decision'],
            'category_counts':dict(Counter(c for s in samples for c in s['categories'])),
            'quality_acceptance':'pending','production_promotion':False}


def validate_annotations(review, annotations):
    if annotations.get('version')!=review['version'] or annotations.get('dataset_id')!=review['dataset_id']:raise ValueError('Annotation version/dataset mismatch')
    if annotations.get('survey_version')=='per_interval_v1':return validate_interval_annotations(review,annotations)
    if annotations.get('survey_version') is not None:raise ValueError('Unsupported survey version')
    lookup={s['word_id']:s for s in review['samples']};seen=set()
    for event in annotations.get('events',[]):
        identifier=event.get('word_id')
        if identifier not in lookup or identifier in seen:raise ValueError('Unknown/duplicate review word')
        seen.add(identifier);sample=lookup[identifier];answers=event.get('judgments',{})
        if type(event.get('submitted',False)) is not bool:raise ValueError('Submission flag must be boolean')
        if not isinstance(event.get('note',''),str):raise ValueError('Notes must be text')
        if set(answers)-set(sample['question_keys']):raise ValueError('Invalid judgment category')
        for key,value in answers.items():
            if value not in QUESTIONS[key]['options']:raise ValueError('Invalid judgment answer')
        unit_answers=event.get('unit_judgments',{})
        if set(unit_answers)-set(sample['recovery_unit_ids']):raise ValueError('Unknown recovery unit')
        if any(value not in ('plausible','implausible','cannot_judge') for value in unit_answers.values()):raise ValueError('Invalid recovery answer')
        if event.get('submitted') and (set(answers)!=set(sample['question_keys']) or set(unit_answers)!=set(sample['recovery_unit_ids'])):raise ValueError('Submitted review incomplete')
    return annotations


def analyze_review(review, annotations=None, experiments=None):
    if annotations is not None:validate_annotations(review,annotations)
    if annotations is not None and annotations.get('survey_version')=='per_interval_v1':return analyze_interval_review(review,annotations)
    events=[e for e in (annotations or {}).get('events',[]) if e.get('submitted')]
    counts={key:Counter() for key in QUESTIONS};unit_votes={};by_word={s['word_id']:s for s in review['samples']}
    boundary_bins=defaultdict(Counter);posterior_judgments=[]
    for event in events:
        for key,value in event['judgments'].items():counts[key][value]+=1
        unit_votes.update(event.get('unit_judgments',{}))
        sample=by_word[event['word_id']]
        if 'boundary_quality' in event['judgments']:
            bins={'>200ms' if r['deviation_ms']>200+EPS else magnitude_bin(r['deviation_ms']) for r in sample['units'] if r['primary_class']=='boundary_deviation'}
            for group in bins:boundary_bins[group][event['judgments']['boundary_quality']]+=1
        if 'low_posterior_quality' in event['judgments']:
            posterior_judgments.append({'word_id':event['word_id'],'scores':[r['score'] for r in sample['units'] if r['primary_class']=='low_posterior'],
                                        'judgment':event['judgments']['low_posterior_quality']})
    quality=counts['accepted_quality'];judgeable=sum(quality.values())-quality['cannot_judge']
    acceptable=(quality['very_good']+quality['mostly_good'])/judgeable if judgeable else None
    recommendation='MORE_VALIDATION_REQUIRED';evidence=[];rules=review['decision_rules'];posterior_evidence=[]
    completion=len(events)/len(review['samples']) if review['samples'] else 0
    for policy in (experiments or {}).get('soft_boundary_experiments',[])+(experiments or {}).get('tolerance_sensitivity',[])+(experiments or {}).get('posterior_sensitivity',[]):
        ids={r['unit_id'] for r in policy.get('newly_eligible_units',[])};votes=[unit_votes[i] for i in ids if unit_votes.get(i) in ('plausible','implausible')]
        rate=votes.count('plausible')/len(votes) if votes else None
        improvement=policy['coverage_percentage']-(experiments or {})['baseline']['coverage_percentage']
        eligible=(completion>=rules['minimum_completion'] and len(votes)>=rules['minimum_reviewed_recoverable_units'] and rate is not None and rate>=rules['minimum_plausible_rate']
                  and acceptable is not None and rate>=acceptable-rules['maximum_accepted_quality_drop'] and improvement>=rules['minimum_improvement_percentage_points']
                  and policy['new_neighbor_conflicts']<=rules['maximum_new_neighbor_conflicts'] and policy['structural_violations']==0 and policy['overlaps']==0)
        evidence.append({'policy':policy['policy'],'reviewed_newly_eligible_units':len(votes),'plausible_rate':rate,'improvement_percentage_points':improvement,'eligible_for_recommendation':eligible})
        if policy['posterior_threshold']<.01:
            quality_supported=(completion>=rules['minimum_completion'] and len(votes)>=rules['minimum_reviewed_recoverable_units'] and rate is not None and rate>=rules['minimum_plausible_rate']
                               and acceptable is not None and rate>=acceptable-rules['maximum_accepted_quality_drop'] and policy['new_neighbor_conflicts']==0 and policy['overlaps']==0 and policy['structural_violations']==0)
            posterior_evidence.append({'threshold':policy['posterior_threshold'],'reviewed_units':len(votes),'plausible_rate':rate,'quality_supported':quality_supported})
        if eligible and policy['posterior_threshold']==.01:
            recommendation='RECOMMEND_SOFT_WORD_BOUNDARY' if policy['policy'].startswith('soft_') else 'RECOMMEND_TOLERANCE_CHANGE'
    if completion>=rules['minimum_completion'] and recommendation=='MORE_VALIDATION_REQUIRED' and judgeable and len(unit_votes)>=rules['minimum_reviewed_recoverable_units']:
        recommendation='KEEP_CURRENT_POLICY'
    return {'version':review['version'],'dataset_id':review['dataset_id'],'completed':len(events),'selected':len(review['samples']),
            'completion_percentage':100*completion,'status':'HUMAN ALIGNMENT REVIEW NOT COMPLETED' if completion<rules['minimum_completion'] else 'ENGINEERING REVIEW COMPLETION REQUIREMENT MET',
            'judgment_counts':{k:dict(v) for k,v in counts.items()},'accepted_broad_acceptable_rate':acceptable,
            'boundary_quality_by_deviation':{k:dict(v) for k,v in boundary_bins.items()},'low_posterior_judgments':posterior_judgments,
            'recovery_unit_judgments':dict(Counter(unit_votes.values())),
            'recommendation':recommendation,'policy_evidence':evidence,'decision_rules':rules,'production_changed':False,
            'posterior_policy':{'current_threshold':.01,'recommendation':'RECOMMEND_THRESHOLD_CHANGE_FOR_SEPARATE_APPROVAL' if any(e['quality_supported'] for e in posterior_evidence) else 'KEEP_CURRENT_THRESHOLD' if completion>=rules['minimum_completion'] and any(e['reviewed_units']>=rules['minimum_reviewed_recoverable_units'] for e in posterior_evidence) else 'MORE_VALIDATION_REQUIRED',
                                'evidence':posterior_evidence,'automatically_applied':False},
            'interpretation':'Engineering listening evidence; not scientific accuracy. Recommendation never writes production.'}


def playable_units(sample):
    return [u for u in sample['units'] if all(isinstance(u.get(k),(int,float)) and math.isfinite(u[k]) for k in ('candidate_start','candidate_end')) and u['candidate_end']>u['candidate_start']]


def validate_interval_annotations(review, annotations):
    lookup={s['word_id']:s for s in review['samples']};seen=set()
    events=annotations.get('events',[])
    if not isinstance(events,list):raise ValueError('Events must be a list')
    for event in events:
        identifier=event.get('word_id')
        if identifier not in lookup or identifier in seen:raise ValueError('Unknown/duplicate review word')
        seen.add(identifier)
        if event.get('survey_version')!='per_interval_v1':raise ValueError('Interval survey event version mismatch')
        if type(event.get('submitted',False)) is not bool:raise ValueError('Submission flag must be boolean')
        if not isinstance(event.get('note',''),str):raise ValueError('Notes must be text')
        if event.get('judgments') or event.get('unit_judgments'):raise ValueError('Legacy answers cannot be mixed into interval survey')
        units={u['unit_id']:u for u in playable_units(lookup[identifier])};answers=event.get('interval_judgments',{})
        if not isinstance(answers,dict) or set(answers)-set(units):raise ValueError('Unknown/unplayable interval')
        for answer in answers.values():
            if not isinstance(answer,dict) or not isinstance(answer.get('heard',''),str):raise ValueError('Heard description must be text')
            if answer.get('severity') not in (None,'none','mild','clear','cannot_judge'):raise ValueError('Invalid interval severity')
            if event.get('submitted') and (answer.get('severity') is None or (answer['severity']!='cannot_judge' and not answer.get('heard','').strip())):raise ValueError('Submitted interval answer incomplete')
        if event.get('submitted') and set(answers)!=set(units):raise ValueError('Submitted review incomplete')
    return annotations


def analyze_interval_review(review, annotations):
    events=[e for e in annotations['events'] if e.get('submitted')];lookup={s['word_id']:s for s in review['samples']}
    counts=Counter();strata={'accepted':Counter(),'unaccepted':Counter(),'shorter_than_40ms':Counter()};rows=[]
    for event in events:
        for unit in playable_units(lookup[event['word_id']]):
            answer=event['interval_judgments'][unit['unit_id']];severity=answer['severity'];counts[severity]+=1
            strata['accepted' if unit['alignment_status']=='aligned' else 'unaccepted'][severity]+=1
            if unit['shorter_than_40ms']:strata['shorter_than_40ms'][severity]+=1
            rows.append({'word_id':event['word_id'],'unit_id':unit['unit_id'],'syllable_text':unit['syllable_text'],
                         'candidate_start':unit['candidate_start'],'candidate_end':unit['candidate_end'],
                         'alignment_status':unit['alignment_status'],'shorter_than_40ms':unit['shorter_than_40ms'],
                         'heard':answer.get('heard',''),'severity':severity,'note':event.get('note','')})
    selected=len(review['samples']);completion=len(events)/selected if selected else 0;judgeable=sum(v for k,v in counts.items() if k!='cannot_judge')
    return {'version':review['version'],'survey_version':'per_interval_v1','dataset_id':review['dataset_id'],
            'completed':len(events),'selected':selected,'completion_percentage':completion*100,
            'status':'HUMAN ALIGNMENT REVIEW NOT COMPLETED' if completion<review['decision_rules']['minimum_completion'] else 'ENGINEERING REVIEW COMPLETION REQUIREMENT MET',
            'reviewed_intervals':len(rows),'total_playable_intervals':sum(len(playable_units(s)) for s in review['samples']),
            'severity_counts':dict(counts),'severity_by_group':{k:dict(v) for k,v in strata.items()},
            'judgeable_intervals':judgeable,'no_cut_or_intrusion_rate':counts['none']/judgeable if judgeable else None,
            'interval_observations':rows,'recommendation':'MORE_VALIDATION_REQUIRED','production_changed':False,
            'interpretation':'Per-interval listening observations. Severity is not automatically converted into legacy plausibility votes or policy promotion.'}
