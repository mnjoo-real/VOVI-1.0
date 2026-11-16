"""Recompute comparable SER metrics from saved predictions; no training or selection."""
import csv
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
LABELS=['happiness','angry','disgust','fear','neutral','sadness','surprise']
YEARS=['4차년도','5차년도','5차년도_2차']
METRICS=['weighted_accuracy','unweighted_accuracy','macro_f1','weighted_f1']


def classification_metrics(y,pred):
    cm=np.zeros((7,7),dtype=int)
    np.add.at(cm,(y,pred),1)
    support=cm.sum(1); predicted=cm.sum(0);tp=cm.diagonal()
    precision=np.divide(tp,predicted,out=np.zeros(7),where=predicted>0)
    recall=np.divide(tp,support,out=np.zeros(7),where=support>0)
    f1=np.divide(2*tp,support+predicted,out=np.zeros(7),where=(support+predicted)>0)
    n=int(cm.sum());accuracy=float(tp.sum()/n)
    assert (support>0).all(), 'All seven classes required for this report'
    return dict(n=n,weighted_accuracy=accuracy,unweighted_accuracy=float(recall.mean()),
        accuracy=accuracy,macro_f1=float(f1.mean()),micro_f1=accuracy,
        weighted_f1=float(np.average(f1,weights=support)),recall_macro=float(recall.mean()),
        uar=float(recall.mean()),precision_macro=float(precision.mean()),
        recall_micro=accuracy,precision_micro=accuracy,
        recall_weighted=float(np.average(recall,weights=support)),
        precision_weighted=float(np.average(precision,weights=support))),cm


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))


def write_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh',action='store_true',help='Replace derived report artifacts from unchanged predictions')
    args=parser.parse_args()
    output=ROOT/'results/ser-comparison-2026-10-21'
    output.mkdir(exist_ok=args.refresh)
    doc=ROOT.parent/'docs/ser-dataset-model-comparison-2026-10-21.md'
    if doc.exists() and not args.refresh:raise FileExistsError(doc)
    base=ROOT/'results/embedding-7emotion-2026-10-15'
    manifest=base/'baseline_split_manifest.jsonl'
    all_records=[json.loads(s) for s in manifest.read_text(encoding='utf8').splitlines()]
    records=[r for r in all_records if r['split']=='test']
    keys=[(r['dataset'],r['wav_id']) for r in records]
    assert len(keys)==len(set(keys))==6585
    q=np.array([r['target'] for r in records]);y=q.argmax(1)
    majority=q.max(1)>=.6;unanimous=q.max(1)==1;four=q.max(1)>=.8
    clean=np.array([len(set(r['votes'])-{'neutral'})<=1 for r in records])
    neutral_minority=np.array([len(set(r['votes']))==1 or (r['votes'].count('neutral')==1 and max(r['votes'].count(l) for l in LABELS)==4) for r in records])
    scopes=dict(full_test_majority=majority,unanimous_test=unanimous,
                clean_four_test=four & clean,inclusive_four_test=four,neutral_minority_test=neutral_minority)
    assert [int(m.sum()) for m in scopes.values()]==[5481,2011,2764,3661,2537]
    scopes.update({year:majority & np.array([r['dataset']==year for r in records]) for year in YEARS})
    definitions=[
        ('D0','전체 soft label', '전체 성공 음성; 합의도 필터·감정 균형 가중치 없음',30805),
        ('D1U','만장일치·비균형','7감정 만장일치만; 균형 가중치 없음',9617),
        ('D1B','만장일치·균형','7감정 만장일치만; 주감정별 균형 가중치',9617),
        ('D2','4명 이상·복합 비중립 제외','만장일치 + 비중립 종류 1개 이하인 4:1; 중립4+비중립1 포함',13346),
        ('D3','4명 이상·복합 비중립 포함','만장일치 + 모든 4:1 조합',17515),
        ('D4','중립4 조합 추가 제외','모든 만장일치(중립5 포함) + 비중립4+중립1만',12199)]
    runs=[
        ('D0','VA-only',ROOT/'results/soft-label-va-2026-10-15/test_predictions.csv','pred_',ROOT/'results/soft-label-va-2026-10-15/mlp16.pt'),
        ('D0','Embedding',base/'heads/embedding_test_predictions.csv','pred_',base/'heads/embedding_mlp64.pt'),
        ('D0','VA+Embedding',base/'heads/embedding_va_test_predictions.csv','pred_',base/'heads/embedding_va_mlp64.pt'),
        ('D1U','Embedding',ROOT/'results/unanimous-balanced-2026-10-21/test_predictions.csv','unanimous_unweighted_',ROOT/'results/unanimous-balanced-2026-10-21/unanimous_unweighted.pt'),
        ('D1B','Embedding',ROOT/'results/unanimous-balanced-2026-10-21/test_predictions.csv','unanimous_balanced_',ROOT/'results/unanimous-balanced-2026-10-21/unanimous_balanced.pt'),
        ('D2','Embedding',ROOT/'results/four-vote-balanced-2026-10-21/test_predictions.csv','exclude_mixed_',ROOT/'results/four-vote-balanced-2026-10-21/exclude_mixed.pt'),
        ('D3','Embedding',ROOT/'results/four-vote-balanced-2026-10-21/test_predictions.csv','include_mixed_',ROOT/'results/four-vote-balanced-2026-10-21/include_mixed.pt'),
        ('D4','Embedding',ROOT/'results/neutral-minority-balanced-2026-10-21/test_predictions.csv','neutral_minority_only_',ROOT/'results/neutral-minority-balanced-2026-10-21/neutral_minority_only.pt')]
    extra=ROOT/'results/remaining-feature-modes-2026-10-21'
    completed_extra=(extra/'summary.json').is_file()
    if completed_extra:
        completed=json.loads((extra/'summary.json').read_text(encoding='utf8'))
        assert completed['n_new_models']==10
        for ds in ['D1U','D1B','D2','D3','D4']:
            for mode,name in [('VA-only','va_only'),('VA+Embedding','embedding_va')]:
                directory=extra/(ds+'_'+name)
                runs.append((ds,mode,directory/'test_predictions.csv','pred_',directory/'head.pt'))
        order={ds:i for i,(ds,_,_,_) in enumerate(definitions)}
        modes=['VA-only','Embedding','VA+Embedding']
        runs.sort(key=lambda r:(order[r[0]],modes.index(r[1])))
    rows=[];perclass=[];soft=[];sources={};available={};cms={}
    for dataset,mode,path,prefix,checkpoint in runs:
        saved=read_csv(path);lookup={(r['dataset'],r['wav_id']):r for r in saved}
        assert len(saved)==len(lookup)==len(keys) and set(lookup)==set(keys)
        ordered=[lookup[k] for k in keys]
        target=np.array([[float(r['target_'+l]) for l in LABELS] for r in ordered])
        np.testing.assert_allclose(target,q,atol=1e-7)
        p=np.array([[float(r[prefix+l]) for l in LABELS] for r in ordered])
        assert np.isfinite(p).all() and np.all((p>=0)&(p<=1)) and np.allclose(p.sum(1),1,atol=1e-6)
        available[dataset,mode]=True
        for file in [path,checkpoint]:
            assert file.is_file()
            sources[str(file.relative_to(ROOT))]=hashlib.sha256(file.read_bytes()).hexdigest()
        for scope,mask in scopes.items():
            m,cm=classification_metrics(y[mask],p[mask].argmax(1))
            rows.append(dict(dataset=dataset,mode=mode,scope=scope,n=m['n'],**{k:m[k] for k in METRICS}))
            cms[dataset,mode,scope]=cm
            for j,l in enumerate(LABELS):
                support=int(cm[j].sum());predicted=int(cm[:,j].sum());tp=int(cm[j,j])
                perclass.append(dict(dataset=dataset,mode=mode,scope=scope,label=l,support=support,predicted=predicted,
                    precision=tp/predicted if predicted else 0,recall=tp/support if support else 0,
                    f1=2*tp/(support+predicted) if support+predicted else 0))
        soft.append(dict(dataset=dataset,mode=mode,n=len(p),soft_ce=float(-np.mean(np.sum(q*np.log(np.clip(p,1e-12,1)),1))),
                         brier=float(np.mean(np.sum((q-p)**2,1)))))
    write_csv(output/'metrics.csv',rows);write_csv(output/'per_class_metrics.csv',perclass)
    confusion=[]
    for (ds,mode,scope),cm in cms.items():
        for i,true_label in enumerate(LABELS):
            for j,predicted_label in enumerate(LABELS):
                confusion.append(dict(dataset=ds,mode=mode,scope=scope,true_label=true_label,
                    predicted_label=predicted_label,count=int(cm[i,j]),row_normalized=float(cm[i,j]/cm[i].sum())))
    write_csv(output/'confusion_matrices.csv',confusion)
    lookup={(r['dataset'],r['mode'],r['scope']):r for r in rows}
    # Cross-check existing saved results before reporting new metrics.
    checks=[('D0','VA-only',ROOT/'results/soft-label-va-2026-10-15/summary.json','selected'),
            ('D0','Embedding',base/'heads/summary.json','embedding'),
            ('D0','VA+Embedding',base/'heads/summary.json','embedding_va')]
    for ds,mode,path,name in checks:
        old=json.loads(path.read_text(encoding='utf8'))['test'][name]['strict_majority']
        r=lookup[ds,mode,'full_test_majority']
        assert abs(r['weighted_accuracy']-old['accuracy'])<1e-12
        assert abs(r['macro_f1']-old['macro_f1'])<1e-12
        assert abs(r['unweighted_accuracy']-old['uar_present_classes'])<1e-12
    for ds,name,folder in [('D1U','unanimous_unweighted','unanimous-balanced-2026-10-21'),('D1B','unanimous_balanced','unanimous-balanced-2026-10-21'),('D2','exclude_mixed','four-vote-balanced-2026-10-21'),('D3','include_mixed','four-vote-balanced-2026-10-21'),('D4','neutral_minority_only','neutral-minority-balanced-2026-10-21')]:
        old=json.loads((ROOT/'results'/folder/'summary.json').read_text(encoding='utf8'))['metrics'][name]['full_test']['strict_majority']
        assert abs(lookup[ds,'Embedding','full_test_majority']['macro_f1']-old['macro_f1'])<1e-12
    if completed_extra:
        for ds in ['D1U','D1B','D2','D3','D4']:
            for mode,name in [('VA-only','va_only'),('VA+Embedding','embedding_va')]:
                old=completed['metrics'][ds+'_'+name]['full_test_majority']
                for k in METRICS:assert abs(lookup[ds,mode,'full_test_majority'][k]-old[k])<1e-12
    coverage=[dict(dataset=ds,mode=mode,status='evaluated' if (ds,mode) in available else 'not_trained') for ds,_,_,_ in definitions for mode in ['VA-only','Embedding','VA+Embedding']]
    write_csv(output/'experiment_coverage.csv',coverage)
    save=dict(status='passed',n_test=6585,n_hard_test=5481,models_evaluated=len(runs),not_trained=sum(r['status']=='not_trained' for r in coverage),
        scopes={k:int(v.sum()) for k,v in scopes.items()},labels=LABELS,sources=sources,
        checks=['Identical full test IDs and original soft targets','All stored probabilities valid',
                'WA equals existing saved accuracy; UA equals existing saved UAR; macro-F1 reproduced',
                'All confusion matrices conserve sample counts and row-normalized sums'],
        metric_set=['Weighted Accuracy','Unweighted Accuracy','Macro F1-Score','Weighted F1-Score','Confusion Matrix'],
        zero_division=0,training_performed=False)
    (output/'verification.json').write_text(json.dumps(save,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    lines=['# SER 데이터셋 조합·입력별 성능 비교','',
        ('작성일: 2026-10-21. 미학습 VA-only·VA+Embedding 10개 모델을 추가 학습해 총 18개 실험을 비교한다. 이 문서 생성 단계에서는 저장 예측만 재집계했다. 배포 모델은 변경하지 않았다.' if completed_extra else '작성일: 2026-10-21. 기존 저장 예측을 재집계했다. 새 학습·모델 선택·배포 변경은 수행하지 않았다.'),'',
        '## 평가 기준','',
        '- 공통 test 원본은 6,585개다. 주 비교표의 hard 정답은 5명 중 3명 이상 동일 감정을 선택한 5,481개다. 나머지 1,104개에는 임의의 hard 정답을 부여하지 않았다.',
        '- 모든 모델은 동일 음성 ID·동일 정답으로 비교했다. 예측은 7감정 확률 argmax이며 confidence 보류 기준은 적용하지 않았다. 배포에서 보류까지 적용한 성능은 아니다.',
        '- 성능 지표 세트: **Weighted Accuracy (WA), Unweighted Accuracy (UA), Macro F1-Score, Weighted F1-Score, Confusion Matrix**. 수치 지표는 0–1 범위이며 표는 소수점 넷째 자리로 표시한다.',
        '- **WA = 전체 정답 수 / 전체 평가 음성 수 = Σ(n_c/N) × Recall_c**. 일반 Accuracy와 같은 값이다. 학습 시 사용한 균형 가중치를 평가에 적용한 값이 아니다.',
        '- **UA = (1/7) × Σ Recall_c**. 7감정의 Recall을 동일 비중으로 평균하며 UAR·balanced accuracy와 같다. WA는 빈도가 큰 감정의 영향을 더 받고 UA는 각 감정에 같은 비중을 준다.',
        '- **Macro F1 = (1/7) × Σ F1_c**, **Weighted F1 = Σ(n_c/N) × F1_c**. n_c는 test의 실제 감정별 음성 수다. 예측하지 않은 감정의 precision은 0 처리했다. 모든 표에는 7감정이 존재한다.',
        f'- **Confusion Matrix: 행=실제 감정, 열=예측 감정**. 문서에는 공통 주 평가 집단의 원시 개수 행렬 {len(runs)}개를 수록하고, 그림에는 원시 개수와 실제 감정별 행 정규화 비율을 함께 표시한다. 모든 선별·연차별 집단의 행렬은 CSV에 보존했다.',
        '- 기존 내부 분할은 이미 여러 차례 탐색했다. 화자/세션 독립성이 보장되지 않으며, 이 표를 독립 외부 검증 또는 test 기반 재튜닝의 근거로 해석하지 않는다.','',
        '## 학습 데이터 조합','', '| ID | 조건 | 정의 | train 음성 수 |','|---|---|---|---:|']
    for ds,title,definition,n in definitions:lines.append(f'| {ds} | {title} | {definition} | {n:,} |')
    lines+=['','D1U는 비균형 대조군이다. D1B·D2·D3·D4는 주감정별 loss 기여를 동일하게 맞췄다. D2·D3·D4는 원래 4:1 soft label을 보존했다. 만장일치 타깃은 one-hot이다. 균형 모델의 softmax를 자연 빈도에서 보정된 평가자 응답 확률로 간주하지 않는다.', '',
        'VA-only는 frozen 모델의 V/A 2차원 → MLP16, Embedding은 frozen encoder의 1,024차원 → MLP64, VA+Embedding은 1,026차원 → MLP64다. Encoder는 재학습하지 않았다. 스케일러는 각 실험 train에서만 계산했다.','',
        ('**6개 데이터 조합 × 3개 입력 유형 = 18개 항목의 학습과 평가를 모두 완료했다.** 추가 10개 모델은 해당 조합의 기존 Embedding 실험과 동일한 train ID·원래 soft label·균형 정책·dev 집단·선택 지표를 사용했다. VA-only는 MLP16/lr=0.01/최대300epoch/patience40, VA+Embedding은 MLP64/lr=0.0015/최대150epoch/patience20이다. 각 입력 유형의 기존 학습 스케줄을 유지했으므로 동일 용량·학습 예산으로 통제한 비교는 아니다. 추가 10개 checkpoint는 모두 test 추론 전에 선택을 고정했다.' if completed_extra else '**새 조합 D1U–D4는 Embedding만 학습했다. 따라서 VA-only·VA+Embedding 10개 항목은 미학습이며 수치를 추정하거나 기존 전체 데이터 성능을 복사하지 않았다.**'), '',
        '## 주 비교: 공통 test 중 3명 이상 동의 (n=5,481)','',
        '| 조합 | 입력 | WA ↑ | UA ↑ | Macro F1-Score ↑ | Weighted F1-Score ↑ |',
        '|---|---|---:|---:|---:|---:|']
    for ds,_,_,_ in definitions:
        for mode in ['VA-only','Embedding','VA+Embedding']:
            r=lookup.get((ds,mode,'full_test_majority'))
            cells=[f'{r[k]:.4f}' for k in METRICS] if r else ['미학습']*len(METRICS)
            lines.append('| '+ds+' | '+mode+' | '+' | '.join(cells)+' |')
    names=dict(unanimous_test='만장일치 공통 test',clean_four_test='4명 이상·복합 비중립 제외 공통 test',inclusive_four_test='4명 이상·복합 비중립 포함 공통 test',neutral_minority_test='중립4 조합 제외 공통 test')
    for scope,title in names.items():
        lines+=['',f'## 선별 집단: {title} (n={int(scopes[scope].sum()):,})','',
            '같은 표 안에서 모델을 비교한다. 선별 집단이 달라지는 표 사이의 수치 차이를 모델 개선으로 해석하지 않는다.','',
            '| 조합 | 입력 | WA ↑ | UA ↑ | Macro F1-Score ↑ | Weighted F1-Score ↑ |',
            '|---|---|---:|---:|---:|---:|']
        for ds,mode,_,_,_ in runs:
            r=lookup[ds,mode,scope]
            lines.append('| '+ds+' | '+mode+' | '+' | '.join(f'{r[k]:.4f}' for k in METRICS)+' |')
    lines+=['','## Confusion Matrix — 공통 test 중 3명 이상 동의 (n=5,481)','',
        '행은 실제 감정, 열은 예측 감정이다. 아래 표의 숫자는 음성 개수이며 각 행의 합은 해당 실제 감정의 support다. 그림의 각 셀은 개수와 행 정규화 백분율을 표시한다.', '',
        '![혼동행렬: 개수 및 행 정규화 비율](<../fine tuning/results/ser-comparison-2026-10-21/confusion_matrices_primary.png>)','']
    for ds,mode,_,_,_ in runs:
        cm=cms[ds,mode,'full_test_majority']
        lines += [f'### {ds} / {mode}', '', '| 실제 \\ 예측 | '+' | '.join(LABELS)+' |', '|---|'+'---:|'*7]
        for i,label in enumerate(LABELS):
            lines.append('| '+label+' | '+' | '.join(str(int(v)) for v in cm[i])+' |')
        lines.append('')
    lines+=['','## 해석','',
        '- 전체 데이터 D0에서는 embedding이 VA-only보다 높은 감정 구분 성능을 보였다. VA 추가(D0 VA+Embedding)는 Macro F1이 조금 높지만 WA·UA·Weighted F1은 낮았다. 차이의 통계적 유의성은 평가하지 않았다.',
        '- Embedding만 비교하면 새 균형 조합 중 D3(모든 4:1 포함)가 전체 공통 test Macro F1과 UA에서 가장 높았다. 기존 D0 Embedding과 비교하면 WA·Macro F1·Weighted F1은 낮고 UA는 높아 지표에 따른 상충이 있다.',
        '- Embedding 실험에서 D4의 중립4 조합 추가 제외는 D2 대비 전체 test macro-F1을 높이지 못했다. 중립은 만장일치만 남아 학습 분포가 달라졌다.',
        '- D1의 dev 선택 집단은 만장일치이며 D2–D4는 공통 inclusive 4명 이상 dev를 사용했다. 실험 간 변화의 원인을 데이터 필터 하나로 단정하지 않는다. seed=20261015 한 번의 결과다.',
        '- 이 문서는 감정 분류 성능이다. 연속 VA 회귀 정확도·음성–emoji 적합도·실제 사용자 평가는 포함하지 않는다.','']
    if completed_extra:
        lines+=['### 조합별 입력 비교 (전체 공통 test)','','| 조합 | 최고 WA 입력 | 최고 UA 입력 | 최고 Macro F1 입력 | 최고 Weighted F1 입력 |','|---|---|---|---|---|']
        for ds,_,_,_ in definitions:
            best=[max(['VA-only','Embedding','VA+Embedding'],key=lambda m:lookup[ds,m,'full_test_majority'][metric]) for metric in METRICS]
            lines.append('| '+ds+' | '+' | '.join(best)+' |')
        lines+=['','이 표는 관측된 수치의 요약이며 test 기반 모델 재선택 또는 통계적으로 확정된 우열을 의미하지 않는다. 추가 10개 모델의 프로토콜은 [학습 설정](<../fine tuning/results/remaining-feature-modes-2026-10-21/protocol.json>)에 있다.','']
    lines+=[
        '## 원본 및 재현','',
        '예측·checkpoint 입력의 SHA-256과 ID/정답 검증 결과는 [verification.json](<../fine tuning/results/ser-comparison-2026-10-21/verification.json>)에 보존했다.', '',
        '- [전체 지표 CSV](<../fine tuning/results/ser-comparison-2026-10-21/metrics.csv>): 모든 표와 연차별 WA·UA·Macro F1·Weighted F1.',
        f'- [전체 혼동행렬 CSV](<../fine tuning/results/ser-comparison-2026-10-21/confusion_matrices.csv>): {len(runs)}모델 × 8평가 집단의 원시 개수·행 정규화 비율.',
        '- [감정별 지표 CSV](<../fine tuning/results/ser-comparison-2026-10-21/per_class_metrics.csv>): support·예측 수·Precision·Recall·F1.',
        f'- [실험 수행 여부 CSV](<../fine tuning/results/ser-comparison-2026-10-21/experiment_coverage.csv>): 18개 조합 중 {len(runs)}개 평가, {save["not_trained"]}개 미학습.',
        '이전 Micro F1·Recall·Precision 및 Soft CE·Brier 표는 현재 문서의 성능 지표 세트에서 제외했다. 원래 학습·예측 파일은 보존했다.','',
        '재현: 프로젝트 루트에서 `python "fine tuning/build_ser_comparison_report.py" --refresh` (NumPy·Matplotlib 필요). 기존 저장 예측에서 파생 문서·집계·그림만 갱신한다.', '',
        '| 조합 / 입력 | 모델 | 저장 예측 |','|---|---|---|']
    for ds,mode,path,_,checkpoint in runs:
        relck=checkpoint.relative_to(ROOT.parent).as_posix();relp=path.relative_to(ROOT.parent).as_posix()
        lines.append(f'| {ds} / {mode} | [checkpoint](<../{relck}>) | [predictions](<../{relp}>) |')
    doc.parent.mkdir(exist_ok=True)
    if (ROOT/'results/ser-calibration-abstention-2026-10-21/summary.json').exists():
        from render_ser_calibration_report import render_report
        render_report(refresh_figures=False)
    else:
        plot_confusions(output,cms,runs)
        doc.write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps(dict(document=str(doc),evaluated=len(runs),missing=save['not_trained'],checks='passed'),ensure_ascii=True))


def plot_confusions(output,cms,runs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    columns=3 if len(runs)>8 else 2
    nrows=(len(runs)+columns-1)//columns
    fig,axes=plt.subplots(nrows,columns,figsize=(9*columns,5.75*nrows),constrained_layout=True)
    short=['Happy','Angry','Disgust','Fear','Neutral','Sad','Surprise']
    for ax,(ds,mode,_,_,_) in zip(axes.flat,runs):
        cm=cms[ds,mode,'full_test_majority']
        norm=cm/cm.sum(1,keepdims=True)
        im=ax.imshow(norm,vmin=0,vmax=1,cmap='Blues')
        ax.set_xticks(range(7),short,rotation=35,ha='right')
        ax.set_yticks(range(7),short)
        ax.set(xlabel='Predicted label',ylabel='True label',title=f'{ds} | {mode} | n={cm.sum():,}')
        for i in range(7):
            for j in range(7):
                ax.text(j,i,f'{cm[i,j]}\n{norm[i,j]*100:.1f}%',ha='center',va='center',fontsize=8,
                        color='white' if norm[i,j]>.5 else 'black')
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.5,label='Fraction within true label (row normalized)')
    for ax in axes.flat[len(runs):]:ax.set_visible(False)
    fig.suptitle('SER confusion matrices | count and row percentage | common majority test',fontsize=16)
    fig.savefig(output/'confusion_matrices_primary.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':main()
