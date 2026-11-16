"""VA separability and unpaired neutral-anchor sensitivity; no model selection."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from compare_soft_va_emoji import ROOT, LABELS, YEARS, weighted_stats, comparisons, write_csv
from build_interval_mapping import save


def variance_fraction(x, q):
    """Between-emotion / total variance under the soft-vote joint distribution."""
    mean = x.mean(0)
    mass = q.sum(0)
    centers = q.T@x/mass[:, None]
    between = (mass[:, None]*(centers-mean)**2).sum(0)/len(x)
    total = x.var(0)
    return dict(total_variance=total.tolist(), between_emotion_variance=between.tolist(),
                between_fraction=(between/total).tolist())


def metrics(q, p, truth):
    ce = float(-np.mean(np.sum(q*np.log(np.maximum(p, 1e-12)), axis=1)))
    pred = p.argmax(1)
    cm = np.zeros((7, 7), int)
    for a, b in zip(truth, pred):
        if a >= 0:
            cm[a, b] += 1
    denom = cm.sum(0)+cm.sum(1)
    f1 = np.divide(2*cm.diagonal(), denom, out=np.zeros(7), where=denom>0)
    recalls = np.divide(cm.diagonal(), cm.sum(1), out=np.zeros(7), where=cm.sum(1)>0)
    return dict(soft_ce=ce, brier=float(np.mean(np.sum((q-p)**2, axis=1))),
                majority_macro_f1=float(f1.mean()), majority_uar=float(recalls.mean()))


def main():
    source = ROOT/'results/soft-va-emoji-2026-10-21'
    output = ROOT/'results/va-scale-diagnostic-2026-10-21'
    output.mkdir(exist_ok=False)
    z = np.load(source/'audio_soft_va.npz')
    x, q, years, splits = z['va'], z['soft_labels'], z['dataset'], z['split']
    assert list(z['labels']) == LABELS
    train, test = splits == 'train', splits == 'test'
    emojis = json.loads((source/'emoji_distributions.json').read_text(encoding='utf-8'))
    train_stats = {l: weighted_stats(x[train], q[train, j]) for j, l in enumerate(LABELS)}
    fractions = {}
    for scope, mask in [('all_descriptive', np.ones(len(x), bool)), ('train', train), *[(y, train & (years==y)) for y in YEARS]]:
        fractions[scope] = variance_fraction(x[mask], q[mask])
    centered = x[train].copy()
    for year in YEARS:
        mask = years[train] == year
        centered[mask] -= centered[mask].mean(0)
    fractions['train_year_centered_diagnostic'] = variance_fraction(centered, q[train])
    save(output/'variance_decomposition.json', fractions)
    # Reuse exact saved VA-only predictions; fit only global and year-specific priors on train.
    path = ROOT/'results/soft-label-va-2026-10-15/test_predictions.csv'
    with path.open(encoding='utf-8-sig', newline='') as stream:
        saved = list(csv.DictReader(stream))
    bykey = {(r['dataset'], r['wav_id']):r for r in saved}
    ordered = [bykey[(str(y), str(w))] for y, w in zip(years[test], z['wav_id'][test])]
    assert len(ordered) == len(saved)
    np.testing.assert_allclose(q[test], [[float(r['target_'+l]) for l in LABELS] for r in ordered])
    p_va = np.array([[float(r['pred_'+l]) for l in LABELS] for r in ordered])
    prior = q[train].mean(0)
    p_global = np.tile(prior, (test.sum(), 1))
    year_priors = {year: q[train & (years==year)].mean(0) for year in YEARS}
    p_year = np.array([year_priors[year] for year in years[test]])
    truth = np.where(q[test].max(1)>=.6, q[test].argmax(1), -1)
    metric_rows=[]
    for name, p in [('global_train_prior', p_global), ('year_train_prior', p_year), ('saved_va_mlp16', p_va)]:
        for scope, mask in [('all', np.ones(test.sum(), bool)), *[(y, years[test]==y) for y in YEARS]]:
            metric_rows.append(dict(model=name, scope=scope, **metrics(q[test][mask], p[mask], truth[mask])))
    old = json.loads((ROOT/'results/embedding-7emotion-2026-10-15/heads/summary.json').read_text(encoding='utf-8'))
    for name in ['embedding', 'embedding_va']:
        d = old['test'][name]
        metric_rows.append(dict(model='saved_'+name+'_mlp64', scope='all',
            soft_ce=d['distribution']['soft_cross_entropy'], brier=d['distribution']['brier_sum_classes'],
            majority_macro_f1=d['strict_majority']['macro_f1'], majority_uar=d['strict_majority']['uar_present_classes']))
    write_csv(output/'existing_split_metrics.csv', metric_rows)
    # Sensitivity scenarios: neutral is the only assumed common semantic anchor.
    neutral = train_stats['neutral']
    e_neutral = next(e for e in emojis if e['emoji_id']=='neutral')
    a_mu, e_mu = np.array(neutral['mean']), np.array(e_neutral['mean'])
    a_sd, e_sd = np.array(neutral['sd']), np.array(e_neutral['sd'])
    scenarios = {'identity': (np.ones(2), np.zeros(2)),
                 'neutral_translation': (np.ones(2), e_mu-a_mu),
                 'neutral_marginal_affine': (e_sd/a_sd, e_mu-(e_sd/a_sd)*a_mu)}
    calibration, scores, tops = {}, [], []
    for scenario, (scale, offset) in scenarios.items():
        transformed = x[train]*scale+offset
        distributions = {l: weighted_stats(transformed, q[train,j]) for j,l in enumerate(LABELS)}
        pairs = comparisons(distributions, emojis)
        calibration[scenario] = dict(scale=scale.tolist(), offset=offset.tolist(), distributions=distributions,
            outside_nominal=int(np.any((transformed<0)|(transformed>1),axis=1).sum()))
        scores.extend(dict(scenario=scenario, **r) for r in pairs)
        for label in LABELS:
            candidates = [r for r in pairs if r['label']==label]
            for metric, reverse in [('sd_rectangle_iou', True), ('gaussian_w2', False)]:
                ranked = sorted(candidates, key=lambda r: (-r[metric] if reverse else r[metric], r['emoji_id']))
                tops.append(dict(scenario=scenario,label=label,metric=metric,emoji_id=ranked[0]['emoji_id'],glyph=ranked[0]['glyph'],score=ranked[0][metric]))
    save(output/'neutral_anchor_sensitivity.json', calibration)
    write_csv(output/'neutral_anchor_scores.csv', scores)
    write_csv(output/'neutral_anchor_best.csv', tops)
    pairwise=[]
    for i, a in enumerate(LABELS):
        for b in LABELS[i+1:]:
            sa,sb=train_stats[a], train_stats[b]
            delta=np.array(sa['mean'])-sb['mean']
            cov=(np.array(sa['covariance'])+sb['covariance'])/2
            pairwise.append(dict(label_a=a,label_b=b, mahalanobis_mean_distance=float(np.sqrt(delta@np.linalg.pinv(cov)@delta)),
                standardized_v_difference=float(abs(delta[0])/np.sqrt(cov[0,0])),
                standardized_a_difference=float(abs(delta[1])/np.sqrt(cov[1,1]))))
    write_csv(output/'train_pairwise_separation.csv', pairwise)
    fig, axes=plt.subplots(1,2,figsize=(11,4))
    for j,ax in enumerate(axes):
        for label in LABELS:
            s=train_stats[label]
            ax.errorbar(s['mean'][j], LABELS.index(label), xerr=s['sd'][j],fmt='o',capsize=3)
        ax.set_yticks(range(7),LABELS)
        ax.set(xlabel=['Valence','Arousal'][j],title='Train soft-weighted mean ± SD',xlim=(0,1))
        ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(output/'audio_separation.png',dpi=170);plt.close(fig)
    inputs=[source/'audio_soft_va.npz',source/'emoji_distributions.json',path,ROOT/'results/embedding-7emotion-2026-10-15/heads/summary.json']
    save(output/'manifest.json',dict(n_audio=len(x),train=int(train.sum()),test=int(test.sum()),
        sources=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in inputs],
        limitations=['Existing exploratory split, previously inspected test; no fresh confirmatory evaluation.',
            'Speaker independence not guaranteed. No inferential confidence intervals.',
            'No paired audio-human VA or audio-emoji targets; scale calibration is not identifiable.',
            'Neutral anchor scenarios are sensitivity analyses only, not validated or deployed calibration.',
            'Embedding metrics reused from saved report; no encoder or head retraining.']))
    lines=['# 음성 VA 구분력·설문 척도 진단','', '## 기존 분할에서의 구분력','',
        '| 입력/모델 | Test soft CE ↓ | Brier ↓ | 다수결 macro-F1 ↑ | UAR ↑ |','|---|---:|---:|---:|---:|']
    for r in metric_rows:
        if r['scope']=='all':
            lines.append(f"| {r['model']} | {r['soft_ce']:.4f} | {r['brier']:.4f} | {r['majority_macro_f1']:.4f} | {r['majority_uar']:.4f} |")
    lines+=['','Train VA 분산 중 soft 감정 간 평균 차이가 설명하는 비율: '+str(np.round(np.array(fractions['train']['between_fraction'])*100,2).tolist())+'% (V, A). 개별 평가자의 감정 선택과 VA가 얼마나 연결되는지 나타내는 기술통계이며 모델 성능의 상한은 아니다.','',
        '## 중립 기준 보정 민감도','', '설문 😐와 음성 neutral 감정을 공통 기준이라고 가정하고 train 음성만으로 보정을 계산했다. 설문은 사람별 반복 평균 40개, 음성은 soft 가중 음성 분포다. 두 산포는 서로 다른 관측 단위이므로 SD 정렬은 검증된 보정이 아니다.','',
        '| 시나리오 | V scale / offset | A scale / offset | W2 최고 emoji 종류 수 |','|---|---:|---:|---:|']
    for name, c in calibration.items():
        count=len({r['emoji_id'] for r in tops if r['scenario']==name and r['metric']=='gaussian_w2'})
        lines.append(f"| {name} | {c['scale'][0]:.4f} / {c['offset'][0]:.4f} | {c['scale'][1]:.4f} / {c['offset'][1]:.4f} | {count} |")
    lines+=['','## 판단과 다음 단계','',
        '- 중립 평행이동과 축별 SD 정렬 모두 W2 최고 후보가 7감정 전부 😐로 집중됐다. 시험한 단순 보정에서는 이모지 구분 문제가 해소되지 않았다.',
        '- 음성을 보지 않고 연차별 감정 빈도만 출력한 기준선의 soft CE 1.5528이 VA 모델 1.6242보다 낮았다. 현재 VA 경로의 효과를 해석할 때 연차별 표본 구성을 반드시 고려해야 한다.',
        '- 현재 모델의 VA 두 값은 감정 구분 정보가 제한적이다. 기존 embedding head는 같은 내부 분할에서 훨씬 높은 구분력을 보였다. 이미 저장된 결과를 재사용했으며 새 모델을 학습하거나 test로 선택하지 않았다.',
        '- 연차별 prior를 기준선에 추가했다. 연차는 배포 입력으로 제안한 것이 아니라 데이터 구성으로 얻는 성능을 확인하는 진단이다. 연차별 결과는 existing_split_metrics.csv에 있다.',
        '- 평행 이동·축별 확대는 좌표 범위와 이모지 순위를 바꿀 수 있지만, 원래 VA의 감정 구분 정보를 추가하지 않는다. 한 중립점만으로 전체 공간의 방향·기울기·비선형 관계를 식별할 수 없다.',
        '- 따라서 현재 자료만으로 학습한 보정을 운영에 채택하지 않는다. 기존 soft 감정 head의 개선과 연속 VA 보정을 구분해서 진행한다.',
        '- 연속 VA 경로를 검증하려면 동일 음성을 사람들이 설문과 같은 VA 척도·설명·기준으로 평가해야 한다. 원래 음성의 감정 이름만으로 임의의 VA 정답을 만들지 않는다.',
        '- 사람 VA 수집 시 연차·감정·합의도·모델 VA 범위를 층화하고 소수 감정도 포함한다. 반복 음성과 다중 평가자로 반복성·평가자 차이를 측정한다. 화자/세션 정보가 확보되면 그룹 단위로 calibration train/dev와 최종 holdout을 분리한다. 정해진 표본 수를 근거 없이 충분하다고 보장하지 않고 pilot으로 산포와 비용을 먼저 확인한다.',
        '- 대응 자료 확보 후 identity·중립 평행이동·2D affine ridge를 사전 정의한 기준선으로 비교한다. 정규화/회귀 계수는 calibration train에서만 학습하고 dev에서 선택한다. 최종 holdout에서 V/A MAE·CCC·축별 기울기/편향 및 구간 포함률을 평가한다.',
        '- 최종 목표가 emoji 선택이면 동일 음성–emoji 적합도 평가도 필요하다. VA 보정 성능만으로 emoji 정확도를 주장하지 않는다. 실제 평가 수집은 기존 보류 상태를 유지하며 이번 작업에서는 수행하지 않았다.','',
        '## 파일','', 'existing_split_metrics.csv, variance_decomposition.json, train_pairwise_separation.csv, neutral_anchor_sensitivity.json, neutral_anchor_scores.csv, neutral_anchor_best.csv, audio_separation.png, manifest.json.','',
        '실행: NumPy·Matplotlib 환경에서 `python "fine tuning/diagnose_va_scale.py"`. 기존 결과 폴더가 있으면 덮어쓰지 않는다.','']
    (output/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(dict(metrics=[r for r in metric_rows if r['scope']=='all'],variance=fractions['train'],scenarios={k:dict(scale=v['scale'],offset=v['offset']) for k,v in calibration.items()}),ensure_ascii=True))


if __name__=='__main__':
    main()
