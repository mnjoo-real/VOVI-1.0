"""Summary first; one dataset+input per section, including abstention matrices."""
import json
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ser_model_catalog import ROOT,LABELS,DEFINITIONS,catalog
from build_ser_comparison_report import read_csv

OUTPUT=ROOT/'results/ser-calibration-abstention-2026-10-21'
DOC=ROOT.parent/'docs/ser-dataset-model-comparison-2026-10-21.md'
POLICIES=['raw_all','calibrated_all','raw_fixed','calibrated_fixed','calibrated_dev_policy']
NAMES=dict(raw_all='원본·전부 표시',calibrated_all='보정·전부 표시',raw_fixed='원본·고정 보류',
           calibrated_fixed='보정·고정 보류',calibrated_dev_policy='보정·dev 선택 보류')


def fmt(value):return 'N/A' if value is None else f'{value:.4f}'
def pct(value):return 'N/A' if value is None else f'{value*100:.1f}%'
def rel(path):return '../'+path.relative_to(ROOT.parent).as_posix()


def figures(entry,model):
    ident=entry['id'];directory=OUTPUT/ident
    arrays=np.load(directory/'test_probabilities.npz')
    fig,axes=plt.subplots(2,2,figsize=(19,15),constrained_layout=True)
    short=['Happy','Angry','Disgust','Fear','Neutral','Sad','Surprise']
    for ax,name in zip(axes.flat,['raw_all','raw_fixed','calibrated_fixed','calibrated_dev_policy']):
        cm=arrays[name+'_confusion'];norm=cm/cm.sum(1,keepdims=True)
        im=ax.imshow(norm,vmin=0,vmax=1,cmap='Blues',aspect='auto')
        ax.set_xticks(range(8),short+['HOLD'],rotation=35,ha='right');ax.set_yticks(range(7),short)
        ax.set(xlabel='Predicted label / abstain',ylabel='True label',title=name)
        for i in range(7):
            for j in range(8):
                ax.text(j,i,f'{cm[i,j]}\n{100*norm[i,j]:.1f}%',ha='center',va='center',fontsize=8,
                        color='white' if norm[i,j]>.5 else 'black')
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.6,label='Fraction within original true class')
    fig.suptitle(f'{entry["dataset"]} | {entry["mode"]} | common majority test n=5,481',fontsize=16)
    fig.savefig(directory/'confusion_display.png',dpi=135);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    for ax,kind in zip(axes,['soft','hard']):
        ax.plot([0,1],[0,1],'k--',lw=1)
        for stage,color in [('raw','tab:orange'),('calibrated','tab:blue')]:
            bins=[b for b in model['calibration'][stage][kind+'_reliability_bins'] if b['n']]
            ax.plot([b['confidence'] for b in bins],[b['observed'] for b in bins],'-o',label=stage,color=color)
        ax.set(xlabel='Mean top probability',ylabel='Mean rater vote fraction' if kind=='soft' else 'Majority correctness rate',
               title='Soft-label reliability (all 6,585)' if kind=='soft' else 'Hard-label reliability (majority 5,481)',
               xlim=(0,1),ylim=(0,1));ax.grid(alpha=.2);ax.legend()
    fig.suptitle(f'{entry["dataset"]} | {entry["mode"]} | T={model["parameters"]["temperature"]:.4f}')
    fig.savefig(directory/'reliability.png',dpi=150);plt.close(fig)


def cm_table(cm):
    lines=['| 실제 \\ 예측 | '+' | '.join(LABELS+['보류'])+' |','|---|'+'---:|'*8]
    for i,l in enumerate(LABELS):lines.append('| '+l+' | '+' | '.join(str(int(x)) for x in cm[i])+' |')
    return lines


def render_report(refresh_figures=True):
    summary=json.loads((OUTPUT/'summary.json').read_text(encoding='utf8'));models=summary['models'];protocol=summary['protocol']
    entries=catalog();assert len(models)==len(entries)==18
    archive=OUTPUT/'report_before_calibration.md'
    if not archive.exists() and DOC.exists():archive.write_bytes(DOC.read_bytes())
    raw_rows=read_csv(ROOT/'results/ser-comparison-2026-10-21/metrics.csv')
    latency_path=ROOT/'results/ser-latency-2026-10-21/summary.json'
    latency=json.loads(latency_path.read_text(encoding='utf8')) if latency_path.exists() else None
    if latency:
        head_times={(r['model'],r['stage']):r for r in latency['heads']}
        audio_times={(r['model'],r['duration_seconds']):r for r in latency['audio']}
    lines=['# SER 데이터셋·입력별 성능, 확률 보정 및 표시 보류 비교','',
        '## Summary','',
        '6개 데이터 조합 × 3개 입력 = 18개 모델. 아래 주 비교는 동일한 test 중 3명 이상 동의한 5,481개 기준이며, 보정 오차는 별도 명시된 전체 6,585개 기준이다. 모델은 재학습하지 않고 확률 보정과 보류만 추가 평가했다.','',
        '### 분류 성능 — 보류 없음','',
        '| 조합 | 입력 | WA ↑ | UA ↑ | Macro F1 ↑ | Weighted F1 ↑ |','|---|---|---:|---:|---:|---:|']
    for e in entries:
        m=models[e['id']]['policies']['raw_all']['conditional']
        lines.append('| '+e['dataset']+' | '+e['mode']+' | '+' | '.join(fmt(m[k]) for k in ['wa','ua','macro_f1','weighted_f1'])+' |')
    lines+=['','Temperature scaling은 argmax를 바꾸지 않으므로 보정 후 보류 없는 WA·UA·F1과 confusion matrix는 위와 동일하다.','',
        '### 확률 보정 — 원본 → 보정','',
        'Soft NLL·Brier·soft ECE는 전체 6,585개, hard ECE는 다수결 5,481개 기준이다. 모두 낮을수록 좋다. soft ECE는 예측 감정의 평가자 득표 비율과 확률을 비교하고 hard ECE는 다수결 정답 일치 여부와 비교한다.','',
        '| 조합 | 입력 | T | Soft NLL ↓ | Brier ↓ | Soft top ECE ↓ | Hard top ECE ↓ |','|---|---|---:|---:|---:|---:|---:|']
    for e in entries:
        m=models[e['id']];a=m['calibration']['raw'];b=m['calibration']['calibrated']
        values=[fmt(m['parameters']['temperature'])]+[fmt(a[k])+' → '+fmt(b[k]) for k in ['soft_nll','soft_brier','soft_top_ece','hard_top_ece']]
        lines.append('| '+e['dataset']+' | '+e['mode']+' | '+' | '.join(values)+' |')
    lines+=['','### 표시 보류 비교','',
        '각 셀은 **다수결 test 표시율 / 표시된 음성의 WA**다. 표시율이 낮으면 높은 WA만으로 우수하다고 판단하지 않는다. 실효 UA는 보류까지 실패로 포함한 감정별 정답 표시율 평균이다.','',
        '| 조합 | 입력 | 원본·고정 | 보정·고정 | 보정·dev 선택 | dev 선택 실효 UA |','|---|---|---:|---:|---:|---:|']
    for e in entries:
        m=models[e['id']]['policies'];values=[]
        for name in ['raw_fixed','calibrated_fixed','calibrated_dev_policy']:
            values.append(pct(m[name]['coverage_hard'])+' / '+fmt(m[name]['conditional']['wa']))
        values.append(fmt(m['calibrated_dev_policy']['effective']['ua']))
        lines.append('| '+e['dataset']+' | '+e['mode']+' | '+' | '.join(values)+' |')
    no_policy=[e['id'] for e in entries if models[e['id']]['parameters']['policy']['force_abstain']]
    lines+=['',f'검증용 dev 목표를 만족하는 보류 기준을 찾지 못한 모델: {len(no_policy)}개'+(' ('+', '.join(no_policy)+')' if no_policy else '')+'. 이 경우 dev 선택 정책은 전부 보류하고 조건부 성능을 N/A로 표시한다.','',
        ]
    if latency:
        meta=latency['metadata']
        lines+=['### Latency — 실제 CPU 측정','',
            f'CPU float32, batch=1, intra-op={meta["threads"]}, inter-op={meta["interop_threads"]}. head는 {meta["head_repeats"]}회, 실제 음성 SER는 모델×길이별 {meta["audio_repeats"]}회 측정한 중앙값(ms)이다. 음성 SER에는 전처리·encoder·필요한 VA projection·학습 head·온도 보정·고정 보류 판단이 포함된다.', '',
            f'장치 식별: {meta["cpu"]}. PyTorch {meta["torch"]}, Python {meta["python"]}. 공유 encoder 로딩 API 시간은 {meta["encoder_load_ms"]/1000:.2f}초이며 반복 측정에서 제외했다. 이는 패키지 import·파일 SHA 검증을 제외하고 이미 읽힌 파일 캐시 상태에서의 로딩 시간으로, 애플리케이션 cold start와 다르다.', '',
            '| 조합 | 입력 | Head 원본 ms | Head 보정+고정 보류 ms | 1초 음성 SER ms | 3초 음성 SER ms | 5초 음성 SER ms | 3초 RTF |',
            '|---|---|---:|---:|---:|---:|---:|---:|']
        for e in entries:
            ident=e['id'];values=[head_times[ident,'raw']['median_ms'],head_times[ident,'calibrated_fixed']['median_ms']]+[audio_times[ident,d]['median_ms'] for d in [1.,3.,5.]]+[audio_times[ident,3.]['median_rtf']]
            lines.append('| '+e['dataset']+' | '+e['mode']+' | '+' | '.join(fmt(x) for x in values)+' |')
        lines+=['','**VA-only도 VA 추출에 동일한 encoder가 필요하다. VA+Embedding은 encoder를 한 번만 실행한다.** 같은 구조의 데이터 조합 간 작은 시간 차이는 시스템 부하·타이밍 노이즈일 수 있다. 전체 SER는 실제 음성 한 파일의 길이별 crop 측정이며 데이터셋 전체 평균이 아니다. 모델 로딩·디스크 읽기/리샘플링·음성 수집/VAD·STT/정렬·네트워크·화면 표시 시간은 제외했다.','']
    lines += [
        '## 공통 평가·보정 기준','',
        '- WA=전체 정확도, UA=7감정 Recall 평균(UAR). Macro F1은 7감정 F1 단순평균, Weighted F1은 해당 평가 집단의 실제 감정 빈도로 가중한다. 학습 균형 가중치를 test에 다시 적용하지 않는다.',
        '- 주 평가의 hard 정답은 3명 이상 동의한 5,481개에만 정의한다. 1,104개의 비다수결 음성은 hard 지표에서 제외하지만 soft 보정 지표와 전체 표시율에는 포함한다.',
        '- 원래 dev 6,585개를 연차×기존 stratum별 SHA 순서로 둘로 나눴다. 온도 학습 '+str(protocol['n_calibration'])+'개와 보류 기준 선택 '+str(protocol['n_policy_dev'])+'개는 서로 겹치지 않는다. test는 보정·기준 선택에 사용하지 않았다.',
        '- 단일 양수 T를 unweighted soft-label NLL로 학습한다. T 탐색 범위는 exp(-3)~exp(3)이며 T=1도 후보에 포함한다. 보정 타깃은 임의 평가자 한 명의 감정 분포이지 다수결 정답 확률이 아니다.',
        '- 고정 보류: 최대 확률≥0.65 및 1·2위 확률 차이≥0.15. 원본과 보정 확률에 같은 기준을 각각 적용한다.',
        '- dev 선택 보류: confidence 0.20~0.95(0.05 간격), margin 0.00~0.50(0.05 간격). 별도 policy-dev의 다수결 WA≥0.80 및 표시 다수결 표본≥100 조건 아래 전체 표시율을 최대화한다. 조건을 충족하지 못하면 전부 보류한다. 80%는 비교용 엔지니어링 목표이며 실제 test 품질 보장이 아니다.',
        '- **조건부 성능**은 표시된 다수결 음성만 평가한다. 표시된 실제 감정이 없는 클래스의 UA·Macro F1 기여는 0으로 처리하고, 나타난 감정 수를 함께 기록한다. 표시 0건이면 N/A다.',
        '- **실효 성능**은 원래 다수결 집단 전체를 분모로 유지하고 보류를 해당 정답 감정의 누락으로 센다. confusion matrix의 8번째 열이 보류다. 행=실제 감정, 열=예측 감정/보류이며 모든 행렬 총합은 5,481이다.',
        '- ECE는 15개 등간격 bin을 사용한 진단 지표다. soft classwise ECE도 CSV에 보존했다. NLL·Brier는 calibration만이 아니라 구분력과 타깃 불확실성도 반영하므로 단독으로 순수 보정 성능이라고 해석하지 않는다.',
        '- 기존 dev는 이미 checkpoint 선택에 사용됐으므로 이번 보정 자료는 완전히 독립적인 새 검증 자료가 아니다. test도 이전 실험에서 탐색했다. 화자/세션 독립성·외부 일반화·통계적 위험 보장은 주장하지 않는다.',
        '- 단일 T로 클래스별 prior 편향을 모두 보정할 수 없다. balanced 학습 모델도 test에서 확률 보정이 개선되지 않을 수 있으며 보정 전후 수치를 그대로 보고한다.',
        '- 여기서 표시는 감정 head의 확률 기준 통과를 뜻한다. 길이·RMS·오디오 유효성 필터, 최종 emoji 적합도 및 사용자 평가는 포함하지 않는다. 운영 모델·confidence 설정은 변경하지 않았다.','',
        '## 데이터 조합','', '| ID | 조건 | 정의 | train 음성 수 |','|---|---|---|---:|']
    for ds,(title,definition,n) in DEFINITIONS.items():lines.append(f'| {ds} | {title} | {definition} | {n:,} |')
    lines+=['','D1U는 비균형 대조군, D1B·D2·D3·D4는 주감정별 loss 기여를 균등화했다. 4:1 soft label을 유지했다. VA-only는 MLP16/최대300epoch, Embedding·VA+Embedding은 MLP64/최대150epoch이므로 동일 용량·학습 예산 비교는 아니다.','']
    scope_titles=dict(full_test_majority='전체 중 다수결',unanimous_test='만장일치',clean_four_test='4명 이상·복합 비중립 제외',
        inclusive_four_test='4명 이상·복합 비중립 포함',neutral_minority_test='중립4 조합 제외')
    for e in entries:
        ident=e['id'];m=models[ident];directory=OUTPUT/ident
        if refresh_figures or not (directory/'confusion_display.png').exists() or not (directory/'reliability.png').exists():figures(e,m)
        arrays=np.load(directory/'test_probabilities.npz')
        lines += [f'## {e["dataset"]} / {e["mode"]} — {DEFINITIONS[e["dataset"]][0]}','',
            f'학습 음성 {DEFINITIONS[e["dataset"]][2]:,}개. [모델](<{rel(e["checkpoint"])}>) · [보정·보류 결과 JSON](<{rel(directory/"summary.json")}>)','',
            '### 분류 성능 — 보류 없음','',
            '| 평가 집단 | n | WA | UA | Macro F1 | Weighted F1 |','|---|---:|---:|---:|---:|---:|']
        for r in raw_rows:
            if r['dataset']==e['dataset'] and r['mode']==e['mode']:
                title=scope_titles.get(r['scope'],r['scope'])
                lines.append('| '+title+' | '+r['n']+' | '+' | '.join(fmt(float(r[k])) for k in ['weighted_accuracy','unweighted_accuracy','macro_f1','weighted_f1'])+' |')
        lines+=['','### 확률 보정','',
            f'T={m["parameters"]["temperature"]:.4f}. 원본과 보정 후 unrestricted argmax는 동일하다. 온도 범위 경계 도달: '+str(m['parameters']['boundary'])+'.','',
            '| 단계 | Soft NLL | Brier | Soft top ECE | Soft classwise ECE | Hard top ECE |','|---|---:|---:|---:|---:|---:|']
        for stage in ['raw','calibrated']:
            c=m['calibration'][stage];lines.append('| '+stage+' | '+' | '.join(fmt(c[k]) for k in ['soft_nll','soft_brier','soft_top_ece','soft_classwise_ece','hard_top_ece'])+' |')
        lines+=['',f'![확률 보정 신뢰도](<{rel(directory/"reliability.png")}>)','','### 표시 보류 적용','']
        policy=m['parameters']['policy']
        if policy['force_abstain']:lines+=['dev 선택 정책: 조건을 만족한 후보가 없어 **전부 보류**.','']
        else:lines += [f'dev 선택 정책: confidence≥{policy["confidence"]:.2f}, margin≥{policy["margin"]:.2f}. policy-dev 표시 다수결 n={policy["dev_accepted_hard"]}, WA={policy["dev_wa"]:.4f}.','']
        lines+=['| 단계 | 전체 표시율 | 다수결 표시율 | 표시 WA | 표시 UA | 표시 Macro F1 | 표시 Weighted F1 | 실효 UA | 표시 실제 감정 수 |',
                '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for name in POLICIES:
            s=m['policies'][name];c=s['conditional']
            lines.append('| '+NAMES[name]+' | '+pct(s['coverage_all'])+' | '+pct(s['coverage_hard'])+' | '+
                ' | '.join(fmt(c[k]) for k in ['wa','ua','macro_f1','weighted_f1'])+' | '+fmt(s['effective']['ua'])+' | '+str(c['present_classes'])+'/7 |')
        lines+=['','전부 보류하거나 특정 감정만 표시하면 조건부 정확도만으로 평가할 수 없다. 아래는 dev 선택 정책의 감정별 표시율이다.','',
            '| 실제 감정 | 전체 다수결 수 | 표시 수 | 보류 수 | 표시율 |','|---|---:|---:|---:|---:|']
        for r in m['policies']['calibrated_dev_policy']['per_class_coverage']:
            lines.append(f'| {r["label"]} | {r["n"]} | {r["n_displayed"]} | {r["n_held"]} | {pct(r["coverage"])} |')
        if latency:
            lines+=['','### Latency — CPU warm inference','',
                'Head 단독: 이미 추출한 실제 dev feature를 CPU tensor로 넣는다. 모델 로딩·feature 추출은 제외하고 정규화·head·확률 변환·점수 list 변환을 포함한다. 보정 행은 온도 보정과 보류 판단도 포함한다.','',
                '| Head 단계 | 중앙값 ms | P95 ms | 반복 수 |','|---|---:|---:|---:|']
            for stage in ['raw','calibrated_fixed','calibrated_dev_policy']:
                r=head_times[ident,stage]
                lines.append(f'| {stage} | {fmt(r["median_ms"])} | {fmt(r["p95_ms"])} | {r["n"]} |')
            lines+=['','실제 음성 → 감정 결정: 동일 녹음에서 2초 지점부터 crop한 1·3·5초 음성을 사용했다. 보정+고정 보류 경로를 측정하며, 한 encoder forward를 공유한다. RTF는 처리 시간/음성 길이로 1 미만이면 처리 계산 시간이 음성 길이보다 짧다는 의미다. 사용자 체감 지연과는 다르다.','',
                '| 음성 길이 | 중앙값 ms | 최소 ms | 최대 ms | Encoder 중앙값 ms | Head+후처리 중앙값 ms | RTF | 반복 수 |',
                '|---|---:|---:|---:|---:|---:|---:|---:|']
            for duration in [1.,3.,5.]:
                r=audio_times[ident,duration]
                lines.append(f'| {duration:.0f}초 | '+' | '.join(fmt(r[k]) for k in ['median_ms','min_ms','max_ms','median_encoder_ms','median_head_post_ms','median_rtf'])+f' | {r["n"]} |')
            lines+=['','전체 SER 반복 수가 적으므로 안정적인 tail latency를 주장하지 않는다. GPU/Colab 측정이 아니며 외부 시스템 부하·CPU affinity는 통제하지 않았다.','']
        lines+=['','### Confusion Matrix','',
            f'![보류 전후 confusion matrix](<{rel(directory/"confusion_display.png")}>)','',
            '**원본·전부 표시 — 개수**','',*cm_table(arrays['raw_all_confusion']),'',
            '**보정·dev 선택 보류 — 개수**','',*cm_table(arrays['calibrated_dev_policy_confusion']),'',
            '원본·고정 및 보정·고정의 행렬은 위 그림과 전체 행렬 CSV에 함께 저장했다.','']
    lines+=['## 원본·검증 및 재현','',
        '- [보정·보류 프로토콜](<'+rel(OUTPUT/'protocol.json')+'>) 및 [test 평가 전 고정 파라미터](<'+rel(OUTPUT/'parameters_before_test.json')+'>).',
        '- [온도 학습 / 기준 선택 dev 분할](<'+rel(OUTPUT/'dev_fold_manifest.csv')+'>).',
        '- [18모델 checkpoint 재현 검증](<'+rel(OUTPUT/'logit_verification.json')+'>).',
        '- [확률 보정 지표 CSV](<'+rel(OUTPUT/'calibration_metrics.csv')+'>).',
        '- [표시·실효 지표 CSV](<'+rel(OUTPUT/'display_metrics.csv')+'>).',
        '- [7×8 전체 confusion matrix CSV](<'+rel(OUTPUT/'confusion_matrices.csv')+'>).',
        '- [감정별 표시율 CSV](<'+rel(OUTPUT/'per_class_display.csv')+'>).',
        '- [보정 전 기존 보고서 보관본](<'+rel(archive)+'>).','',
        '재현 순서: `.venv/Scripts/python.exe "fine tuning/extract_ser_calibration_logits.py"` → `python "fine tuning/evaluate_ser_calibration.py"` → `python "fine tuning/render_ser_calibration_report.py"`. 앞의 두 단계는 완료 결과를 덮어쓰지 않는다. 문서·그림만 다시 생성하려면 마지막 단계만 실행한다.','',
        '방법 참고: [Temperature scaling 연구](https://proceedings.mlr.press/v70/guo17a.html), [확률 보정과 독립 자료 원칙](https://scikit-learn.org/stable/modules/calibration.html).','']
    if latency:
        lines+=['### Latency 원본','',
            '- [장치·프로토콜·제한 및 encoder 로딩 시간](<'+rel(latency_path.parent/'metadata.json')+'>).',
            '- [Head 원시 측정](<'+rel(latency_path.parent/'head_measurements.csv')+'>) / [Head 요약](<'+rel(latency_path.parent/'head_summary.csv')+'>).',
            '- [실제 음성 SER 원시 측정](<'+rel(latency_path.parent/'audio_measurements.csv')+'>) / [음성 길이별 요약](<'+rel(latency_path.parent/'audio_summary.csv')+'>).','',
            '재현: `.venv/Scripts/python.exe "fine tuning/benchmark_ser_latency.py"` → `python "fine tuning/render_ser_calibration_report.py" --skip-figures`. benchmark는 기존 결과 폴더를 덮어쓰지 않는다.','']
    DOC.write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('Reorganized report written: '+str(DOC),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--skip-figures',action='store_true',help='Reuse existing plots while updating report tables')
    arguments=parser.parse_args()
    render_report(refresh_figures=not arguments.skip_figures)
