"""Preserve five categorical votes and their separately rated intensities."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

LABELS=('Happiness','Angry','Disgust','Fear','Neutral','Sadness','Surprise')
GROUPS=('neutral_only','nonneutral_unanimous','one_nonneutral_plus_neutral',
        'multiple_nonneutral_plus_neutral','multiple_nonneutral_without_neutral')


def summarize_votes(votes,intensities):
    if len(votes)!=5 or len(intensities)!=5 or any(x not in LABELS for x in votes):
        raise ValueError('Expected five valid categorical annotations')
    if any(type(x) is not int or x not in (0,1,2) for x in intensities):
        raise ValueError('Expected observed ordinal intensity values 0, 1 or 2')
    counts=Counter(votes); nonneutral=[x for x in counts if x!='Neutral']; neutral=counts['Neutral']
    if not nonneutral: group='neutral_only'
    elif len(nonneutral)==1: group='one_nonneutral_plus_neutral' if neutral else 'nonneutral_unanimous'
    else: group='multiple_nonneutral_plus_neutral' if neutral else 'multiple_nonneutral_without_neutral'
    top=max(counts.values()); winners=[x for x in LABELS if counts[x]==top]
    nn_top=max((counts[x] for x in nonneutral),default=0)
    nn_winners=[x for x in nonneutral if counts[x]==nn_top]
    return dict(group=group,votes=votes,intensities=intensities,
        vote_counts={x:counts[x] for x in LABELS},neutral_votes=neutral,
        nonneutral_distinct=len(nonneutral),nonneutral_votes=5-neutral,
        majority_label=winners[0] if top>=3 else None,top_vote_count=top,
        top_vote_tied=len(winners)>1,top_vote_tied_among_nonneutral=len([x for x in winners if x!='Neutral'])>1,
        nonneutral_max_count_tied=len(nn_winners)>1,
        single_nonneutral_label=nonneutral[0] if len(nonneutral)==1 else None,
        vote_fractions={x:counts[x]/5 for x in LABELS},
        intensity_mean_all_raters=sum(intensities)/5,
        intensity_mean_by_label={x:sum(y for v,y in zip(votes,intensities) if v==x)/counts[x] for x in counts},
        vote_pattern=' + '.join(f'{x}:{counts[x]}' for x in LABELS if counts[x]),
        vote_fraction_is_measured_emotion_intensity=False)


def load_annotations(root, csv_source=None):
    root=Path(root); sources=list(root.glob('*.csv'))
    if csv_source is None:
        if len(sources)!=1: raise ValueError('Multiple dataset CSVs: select --csv explicitly or run analyze_all_years.py')
        source=sources[0]
    else:
        source=root/Path(csv_source)
    with source.open(encoding='cp949',newline='') as stream:
        reader=csv.DictReader(stream)
        normalized={''.join(k.split()):k for k in reader.fieldnames}
        rows=list(reader)
    audio={}
    audio_root=root/source.stem if (root/source.stem).is_dir() else root
    for p in audio_root.rglob('*.wav'):
        if p.stem in audio: raise ValueError('Duplicate audio ID: '+p.stem)
        audio[p.stem]=p.relative_to(root).as_posix()
    records=[]; seen=set()
    for row in rows:
        ident=row['wav_id'].strip()
        if ident in seen: raise ValueError('Duplicate CSV ID: '+ident)
        seen.add(ident)
        raw_votes=[row[normalized[f'{i}번감정']].strip() for i in range(1,6)]
        canonical={label.casefold():label for label in LABELS}
        votes=[canonical.get(label.casefold(),label) for label in raw_votes]
        strengths=[int(row[normalized[f'{i}번감정세기']]) for i in range(1,6)]
        records.append(dict(wav_id=ident,dataset=source.stem,raw_votes=raw_votes,audio_path=audio.get(ident),audio_available=ident in audio,
            **summarize_votes(votes,strengths)))
    return records,dict(csv_name=source.name,csv_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        csv_encoding='cp949',audio_root=str(audio_root),wav_files=len(audio),unreferenced_audio_ids=sorted(set(audio)-seen))


def composition_report(records):
    counts=Counter(x['group'] for x in records); n=len(records)
    mixed=[x for x in records if x['nonneutral_distinct']>=2]
    neutral_mixed=[x for x in records if x['group']=='one_nonneutral_plus_neutral']
    return dict(rows=n,groups={g:dict(count=counts[g],percent=100*counts[g]/n if n else None) for g in GROUPS},
        multiple_nonneutral_total=dict(count=len(mixed),percent=100*len(mixed)/n if n else None),
        multiple_nonneutral_top_ties=sum(x['top_vote_tied'] for x in mixed),
        multiple_nonneutral_top_ties_among_nonneutral=sum(x['top_vote_tied_among_nonneutral'] for x in mixed),
        multiple_nonneutral_any_nonneutral_max_ties=sum(x['nonneutral_max_count_tied'] for x in mixed),
        single_nonneutral_neutral_combinations=dict(Counter(x['vote_pattern'] for x in neutral_mixed)),
        single_nonneutral_vote_counts_by_label={label:dict(Counter(x['vote_counts'][label] for x in records
            if x['single_nonneutral_label']==label)) for label in LABELS if label!='Neutral'},
        all_patterns=dict(Counter(x['vote_pattern'] for x in records)),
        eligible_for_initial_clean_analysis=sum(x['nonneutral_distinct']<=1 for x in records),
        annotation_intensity_by_single_emotion_votes={label:{str(k):dict(
            count=len(group),mean_all_rater_intensity=sum(x['intensity_mean_all_raters'] for x in group)/len(group),
            mean_matching_rater_intensity=sum(x['intensity_mean_by_label'][label] for x in group)/len(group))
            for k in range(1,6) if (group:=[x for x in records if x['single_nonneutral_label']==label and x['vote_counts'][label]==k])}
            for label in LABELS if label!='Neutral'})


def write_analysis(root,output,csv_source=None):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    records,source=load_annotations(root,csv_source)
    report=dict(source=source,all_csv_rows=composition_report(records),
        audio_matched_rows=composition_report([x for x in records if x['audio_available']]),
        interpretation='Votes measure agreement/support, not demonstrated emotion strength. Ordinal intensity and continuous VA remain separate.',
        model_inference_run=False,training_run=False)
    (output/'annotation_composition.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    with (output/'annotation_records.jsonl').open('w',encoding='utf-8') as stream:
        for record in records: stream.write(json.dumps(record,ensure_ascii=False)+'\n')
    with (output/'composition_summary.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['scope','group','count','percent']); writer.writeheader()
        for scope in ('all_csv_rows','audio_matched_rows'):
            for group,stats in report[scope]['groups'].items(): writer.writerow(dict(scope=scope,group=group,**stats))
    titles=dict(neutral_only='Neutral 5명',nonneutral_unanimous='비중립 감정 하나에 5명 합의',
        one_nonneutral_plus_neutral='비중립 감정 하나 + Neutral',
        multiple_nonneutral_plus_neutral='비중립 감정 여러 개 + Neutral',
        multiple_nonneutral_without_neutral='비중립 감정 여러 개, Neutral 없음')
    lines=['# 5명 감정 응답 조합 분석','',f"| 조합 | CSV 전체 ({report['all_csv_rows']['rows']:,}행) | 음성 연결 ({report['audio_matched_rows']['rows']:,}행) |",
        '| --- | ---: | ---: |']
    for group in GROUPS:
        stats=[report[scope]['groups'][group] for scope in ('all_csv_rows','audio_matched_rows')]
        lines.append('| '+titles[group]+' | '+' | '.join(f"{x['count']:,} ({x['percent']:.2f}%)" for x in stats)+' |')
    for scope,title in (('all_csv_rows','CSV 전체'),('audio_matched_rows','음성 연결')):
        data=report[scope]; mixed=data['multiple_nonneutral_total']
        lines.append(f"{title}: 복합 비중립 감정 {mixed['count']:,}개 ({mixed['percent']:.2f}%). "
            f"최다 응답 동률 {data['multiple_nonneutral_top_ties']:,}개, "
            f"비중립 감정끼리 최다 동률 {data['multiple_nonneutral_top_ties_among_nonneutral']:,}개. "
            f"단일 비중립/Neutral 분석 후보 {data['eligible_for_initial_clean_analysis']:,}개.")
    lines+=['',
        '', '응답 비율은 합의도·지지도이며 측정된 감정 세기나 VA 정답이 아니다.',
        '5개 원 라벨·0/1/2 감정세기·7개 감정별 응답 비율을 모두 별도로 보존한다.',
        '복합 감정도 VA는 추출하며 초기 경계 분석에서만 구분한다. 모델 추론·threshold 학습은 아직 실행 전.','']
    (output/'annotation_summary.md').write_text('\n'.join(lines),encoding='utf-8')
    return report


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--csv',type=Path,help='CSV filename for one year within the dataset root')
    parser.add_argument('--output',type=Path,default=Path(__file__).parent/'results')
    args=parser.parse_args()
    report=write_analysis(args.dataset,args.output,args.csv)
    print(json.dumps({scope:{k:v for k,v in report[scope].items() if k in ('rows','groups','multiple_nonneutral_total','multiple_nonneutral_top_ties','multiple_nonneutral_top_ties_among_nonneutral','eligible_for_initial_clean_analysis')} for scope in ('all_csv_rows','audio_matched_rows')},indent=2))
