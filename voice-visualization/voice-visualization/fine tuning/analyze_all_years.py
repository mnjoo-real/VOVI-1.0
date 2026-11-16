"""Reproduce per-year vote analysis and the combined comparison document."""
import argparse
import json
from pathlib import Path
from annotations import GROUPS, LABELS, composition_report, write_analysis


def analyze(root, output):
    sources=sorted(root.glob('*.csv'))
    if not sources:
        raise ValueError('No dataset CSV found')
    reports={}
    records=[]
    for source in sources:
        target=output/source.stem
        reports[source.stem]=write_analysis(root,target,source.name)
        records.extend(json.loads(line) for line in (target/'annotation_records.jsonl').read_text(encoding='utf-8').splitlines())
    combined={scope:composition_report(rows) for scope,rows in (
        ('all_csv_rows',records),('audio_matched_rows',[r for r in records if r['audio_available']]))}
    combined['sources']={name:report['source'] for name,report in reports.items()}
    combined['model_inference_run']=False
    combined['training_run']=False
    (output/'all_years_composition.json').write_text(json.dumps(combined,ensure_ascii=False,indent=2),encoding='utf-8')
    with (output/'all_years_records.jsonl').open('w',encoding='utf-8') as stream:
        for row in records:
            stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    titles=['Neutral 5명','비중립 감정 하나에 5명 합의','비중립 감정 하나 + Neutral',
            '비중립 감정 여러 개 + Neutral','비중립 감정 여러 개, Neutral 없음']
    names=list(reports)+['전체 합계']
    scopes=[reports[n]['all_csv_rows'] for n in reports]+[combined['all_csv_rows']]
    lines=['# 연도별 5명 감정 응답 조합 분석','',
           '각 열의 비율은 해당 CSV 전체 행을 분모로 계산했다. 1~5번은 감정 종류 번호가 아니라 평가자 5명의 응답 열이다.',
           '', '| 응답 조합 | '+' | '.join(names)+' |','| --- | '+' | '.join(['---:']*len(names))+' |']
    lines.append('| 전체 행 | '+' | '.join(f"{s['rows']:,}" for s in scopes)+' |')
    for group,title in zip(GROUPS,titles):
        lines.append('| '+title+' | '+' | '.join(f"{s['groups'][group]['count']:,} ({s['groups'][group]['percent']:.2f}%)" for s in scopes)+' |')
    lines+=['','| 추가 지표 | '+' | '.join(names)+' |','| --- | '+' | '.join(['---:']*len(names))+' |']
    for key,title in [('multiple_nonneutral_top_ties','최다 응답 동률'),
                      ('multiple_nonneutral_top_ties_among_nonneutral','비중립 감정끼리 최다 응답 동률'),
                      ('eligible_for_initial_clean_analysis','초기 단일 감정/Neutral 분석 후보')]:
        lines.append('| '+title+' | '+' | '.join(f"{s[key]:,}" for s in scopes)+' |')
    lines.append('| 비중립 여러 감정 합계 | '+' | '.join(f"{s['multiple_nonneutral_total']['count']:,} ({s['multiple_nonneutral_total']['percent']:.2f}%)" for s in scopes)+' |')
    lines+=['','동률 지표는 비중립 감정이 여러 개 존재하는 발화에서 계산한다. 예: Angry 2 + Sadness 2 + Neutral 1은 두 동률 지표 모두에 포함된다. Angry 2 + Neutral 2 + Sadness 1은 전체 최다 동률에만 포함된다.',
            '', '| 연도 | CSV 행 | 연결된 음성 | 누락 음성 | CSV 밖 음성 |','| --- | ---: | ---: | ---: | ---: |']
    for name,r in reports.items():
        lines.append(f"| {name} | {r['all_csv_rows']['rows']:,} | {r['audio_matched_rows']['rows']:,} | {r['all_csv_rows']['rows']-r['audio_matched_rows']['rows']:,} | {len(r['source']['unreferenced_audio_ids']):,} |")
    lines+=['','## 응답 비율과 실제 세기 비교','',
            '아래 값은 다른 비중립 감정 없이 해당 감정과 Neutral만 있는 발화에서, 해당 감정을 선택한 평가자의 0/1/2 세기를 평균낸 값이다. 순서척도 평균은 기술통계이며 VA 정답이 아니다. 3표와 5표는 서로 다른 발화 집단이므로 인과적 비교도 아니다.',
            '', '| 연도 | 감정 | 3표: 발화 수 / 해당 감정 평가 세기 평균 | 5표: 발화 수 / 해당 감정 평가 세기 평균 |',
            '| --- | --- | ---: | ---: |']
    for name,r in reports.items():
        for label in LABELS:
            if label=='Neutral': continue
            groups=r['all_csv_rows']['annotation_intensity_by_single_emotion_votes'][label]
            cells=[]
            for k in ('3','5'):
                g=groups.get(k)
                cells.append(f"{g['count']:,} / {g['mean_matching_rater_intensity']:.3f}" if g else '없음')
            lines.append('| '+name+' | '+label+' | '+' | '.join(cells)+' |')
    lines+=['','## 해석과 다음 단계','',
            '응답 조합을 보존하고 초기 threshold 분석을 단일 비중립 감정/Neutral 집단부터 진행하는 방향은 타당하다. 다만 합의도가 곧 감정 세기라는 전제는 검증이 필요하다. 5표와 3표+Neutral 2표를 별도 집단으로 저장하되 응답 지지도, 평가자가 직접 매긴 세기, 모델 VA를 분리한다.',
            '복합 감정 발화도 삭제하지 않고 VA를 추출한다. 초기 경계 추정에서는 제외할 수 있지만, 최종 평가는 전체 발화와 복합 감정 집단을 따로 보고해야 쉬운 발화만 평가하는 편향을 피할 수 있다. 이후 soft-label 학습 대상으로도 남긴다.',
            '연도마다 조합 분포가 다를 수 있으므로 전체 합계만 보고 threshold를 정하지 않는다. 연도별·감정별 성능, 혼동행렬, macro-F1, 중립 오탐률을 비교하고 개발 데이터에서 threshold를 정한 뒤 별도 테스트 데이터에서 고정 평가한다. 화자/세션 식별자를 확보하면 해당 단위로 분리하고, 없으면 중복 음성·전사 누출을 점검하며 평가 한계를 명시한다.',
            '범주 라벨과 평가 세기만으로 연속 VA 정답을 만들 수는 없다. 현재 단계는 frozen 모델의 VA 추출 및 범주 판정 경계 보정이다. 모델 가중치의 VA 회귀 fine-tuning은 실제 VA 라벨 또는 별도의 정당화된 학습 목적이 준비된 후 진행한다.',
            '설문에서 얻은 emoji VA 위치는 표시 후보의 prototype으로 사용한다. 음성 모델의 VA와 같은 척도라는 보장이 없으므로 별도 보정·검증을 거친 다음 emoji 구조를 재설계한다.',
            '', '현재 분석은 CSV와 음성 파일 대응 확인만 수행했다. audEERING 추론, GPU 성능 측정, threshold 최적화, 가중치 학습은 수행하지 않았다.',
            '', '참고: [Troiano et al., 2021](https://aclanthology.org/2021.wassa-1.5/)은 텍스트 감정의 강도·확신·합의도의 관련성을 보고하지만 한국어 음성에서 동일성을 입증하지 않는다. [Atcheson et al., 2018](https://www.isca-archive.org/interspeech_2018/atcheson18_interspeech.html)은 연속 음성 감정 평가의 불일치에 신호 자체의 체계적 모호성이 있음을 보여준다. 위 운영 방안은 이 근거와 현재 데이터 구조를 바탕으로 한 권장안이다.','']
    (output/'annotation_summary.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({name:{'rows':r['all_csv_rows']['rows'],'mixed':r['all_csv_rows']['multiple_nonneutral_total']} for name,r in reports.items()},ensure_ascii=True,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path(__file__).parent/'results')
    args=parser.parse_args()
    analyze(args.dataset,args.output)
