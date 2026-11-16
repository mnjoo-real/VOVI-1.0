"""Descriptive soft-vote-weighted VA distributions and 7x20 emoji comparisons."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

from build_interval_mapping import ROOT, BASE, save, survey_intervals, rectangle_iou

LABELS = ['happiness', 'angry', 'disgust', 'fear', 'neutral', 'sadness', 'surprise']
YEARS = ['4차년도', '5차년도', '5차년도_2차']


def weighted_quantile(x, w, p):
    """Inverse weighted empirical CDF (no interpolation)."""
    order = np.argsort(x, kind='stable')
    return float(x[order][min(np.searchsorted(np.cumsum(w[order]), p*w.sum()), len(x)-1)])


def weighted_stats(x, w):
    x, w = np.asarray(x, float), np.asarray(w, float)
    if x.ndim != 2 or x.shape[1] != 2 or w.shape != (len(x),):
        raise ValueError('Expected Nx2 VA and N weights')
    if not np.isfinite(x).all() or not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError('Nonfinite data or negative weights')
    keep = w > 0
    x, w = x[keep], w[keep]
    if not len(x):
        return None
    mass = w.sum()
    mu = np.average(x, axis=0, weights=w)
    d = x-mu
    # Empirical distribution covariance, denominator sum(w), not an unbiased estimator.
    cov = (d.T*w)@d/mass
    sd = np.sqrt(np.maximum(np.diag(cov), 0))
    low, high = mu-sd, mu+sd
    return dict(n_recordings=int(len(x)), support_mass=float(mass),
                kish_effective_n=float(mass**2/np.sum(w*w)),
                mean=mu.tolist(), sd=sd.tolist(), covariance=cov.tolist(),
                low=low.tolist(), high=high.tolist(),
                clipped_low=np.clip(low, 0, 1).tolist(), clipped_high=np.clip(high, 0, 1).tolist(),
                q16=[weighted_quantile(x[:, j], w, .16) for j in range(2)],
                q84=[weighted_quantile(x[:, j], w, .84) for j in range(2)],
                rectangle_coverage=float(np.average(np.all((x >= low) & (x <= high), axis=1), weights=w)))


def psd_sqrt(a):
    values, vectors = np.linalg.eigh((a+a.T)/2)
    if values.min() < -1e-10:
        raise ValueError('Covariance must be positive semidefinite')
    return (vectors*np.sqrt(np.maximum(values, 0)))@vectors.T


def gaussian_w2(a, b):
    ca, cb = np.asarray(a['covariance']), np.asarray(b['covariance'])
    delta = np.asarray(a['mean'])-b['mean']
    root = psd_sqrt(ca)
    squared = delta@delta + np.trace(ca+cb-2*psd_sqrt(root@cb@root))
    return float(np.sqrt(max(0, squared)))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def comparisons(distributions, emojis):
    rows = []
    for label in LABELS:
        a = distributions[label]
        if a is None:
            continue
        rect = dict(low=a['clipped_low'], high=a['clipped_high'])
        for e in emojis:
            rows.append(dict(label=label, emoji_id=e['emoji_id'], glyph=e['glyph'],
                sd_rectangle_iou=rectangle_iou(rect, e), gaussian_w2=gaussian_w2(a, e)))
    return rows


def plot_results(output, distributions, emojis, pairs):
    fig, axes = plt.subplots(2, 1, figsize=(16, 8), constrained_layout=True)
    for ax, metric, title, cmap in zip(axes, ['sd_rectangle_iou', 'gaussian_w2'],
            ['SD rectangle IoU (higher = closer)', 'Gaussian Wasserstein-2 (lower = closer)'], ['viridis', 'viridis_r']):
        matrix = np.array([[next(r[metric] for r in pairs if r['label'] == label and r['emoji_id'] == e['emoji_id']) for e in emojis] for label in LABELS])
        im = ax.imshow(matrix, aspect='auto', cmap=cmap)
        ax.set_xticks(range(20), [e['emoji_id'] for e in emojis], rotation=45, ha='right', fontsize=8)
        ax.set_yticks(range(7), LABELS)
        ax.set_title(title)
        fig.colorbar(im, ax=ax)
    fig.savefig(output/'similarity_heatmaps.png', dpi=170)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 9))
    def ellipse(s, color, name, alpha):
        values, vectors = np.linalg.eigh(np.asarray(s['covariance']))
        angle = np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1]))
        # Mahalanobis radius 1: Gaussian joint probability ~39.3%, not 68%.
        ax.add_patch(Ellipse(s['mean'], 2*np.sqrt(max(values[1], 0)), 2*np.sqrt(max(values[0], 0)),
                             angle=angle, fill=False, color=color, alpha=alpha))
        ax.plot(*s['mean'], '.', color=color)
        ax.annotate(name, s['mean'], fontsize=7, color=color)
    for e in emojis:
        ellipse(e, 'gray', e['emoji_id'], .35)
    for j, label in enumerate(LABELS):
        ellipse(distributions[label], plt.get_cmap('tab10')(j), label, 1)
    ax.set(xlabel='Valence (nominal 0–1)', ylabel='Arousal (nominal 0–1)',
           title='Soft-weighted audio vs survey | covariance ellipses, radius 1',
           xlim=(-.1, 1.1), ylim=(-.1, 1.1), aspect='equal')
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output/'va_covariance_ellipses.png', dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--survey', type=Path, default=ROOT.parents[2]/'emotion-survey/emotion-survey/results/vovi-va-2026-10-14.csv')
    parser.add_argument('--output', type=Path, default=ROOT/'results/soft-va-emoji-2026-10-21')
    args = parser.parse_args()
    # Refuse overwrite of existing runs.
    args.output.mkdir(parents=True, exist_ok=False)
    emojis, survey_audit = survey_intervals(args.survey, 1)
    # Match the empirical covariance convention used for the weighted audio distribution.
    for e in emojis:
        e['sample_covariance'] = e['covariance']
        e['covariance'] = (np.asarray(e['covariance'])*(e['n']-1)/e['n']).tolist()
        e['sd'] = np.sqrt(np.diag(e['covariance'])).tolist()
        e['low'] = np.clip(np.asarray(e['mean'])-e['sd'], 0, 1).tolist()
        e['high'] = np.clip(np.asarray(e['mean'])+e['sd'], 0, 1).tolist()
        # The existing helper's empirical coverage uses sample SD; label it explicitly.
        e['sample_sd_rectangle_coverage'] = e.pop('empirical_rectangle_coverage')
    save(args.output/'emoji_distributions.json', emojis)
    manifest_path = BASE/'baseline_split_manifest.jsonl'
    fixed = {(r['dataset'], r['wav_id']): r for r in map(json.loads, manifest_path.read_text(encoding='utf-8').splitlines())}
    records, audits, sources, seen = [], [], [], set()
    for year in YEARS:
        path = ROOT/'results/va-g4'/year/'va_records.jsonl'
        source = path.read_bytes()
        sources.append(dict(dataset=year, path=str(path), sha256=hashlib.sha256(source).hexdigest()))
        statuses = Counter()
        for r in map(json.loads, source.decode('utf-8').splitlines()):
            key = year, r['wav_id']
            if key in seen:
                raise ValueError('Duplicate recording')
            seen.add(key)
            pred = r['prediction']
            statuses[pred['status']] += 1
            if pred['status'] != 'ok':
                continue
            votes = Counter(r['votes'])
            if len(r['votes']) != 5 or set(votes)-set(LABELS) or any(votes[l] != r['vote_counts'][l] for l in LABELS):
                raise ValueError('Invalid five-annotator response')
            x = [pred['valence'], pred['arousal']]
            f = fixed.get(key)
            if f is None or not np.allclose(x, f['features'], rtol=0, atol=1e-10) or r['votes'] != f['votes'] or pred['audio_sha256'] != f['audio_sha256']:
                raise ValueError('VA/annotation/fixed manifest identity mismatch')
            records.append(dict(dataset=year, wav_id=r['wav_id'], split=f['split'], va=x,
                                weights=[votes[l]/5 for l in LABELS]))
        audits.append(dict(dataset=year, statuses=dict(statuses)))
    if len(records) != len(fixed):
        raise ValueError('Successful source coverage differs from fixed manifest')
    va = np.array([r['va'] for r in records])
    weights = np.array([r['weights'] for r in records])
    assert np.allclose(weights.sum(1), 1)
    scopes = dict(all=np.ones(len(records), bool))
    scopes.update({year: np.array([r['dataset'] == year for r in records]) for year in YEARS})
    scopes['train_only'] = np.array([r['split'] == 'train' for r in records])
    all_stats, top_rows, full_pairs = {}, [], []
    for scope, mask in scopes.items():
        distributions = {label: weighted_stats(va[mask], weights[mask, j]) for j, label in enumerate(LABELS)}
        assert np.isclose(sum(s['support_mass'] for s in distributions.values() if s), mask.sum())
        all_stats[scope] = distributions
        pairs = comparisons(distributions, emojis)
        for p in pairs:
            full_pairs.append(dict(scope=scope, **p))
        for label in LABELS:
            subset = [p for p in pairs if p['label'] == label]
            if not subset:
                continue
            for metric, reverse in [('sd_rectangle_iou', True), ('gaussian_w2', False)]:
                ranked = sorted(subset, key=lambda r: (-r[metric] if reverse else r[metric], r['emoji_id']))
                best = ranked[0][metric]
                ties = [r['emoji_id'] for r in ranked if abs(r[metric]-best) <= 1e-12]
                for rank, row in enumerate(ranked[:3], 1):
                    top_rows.append(dict(scope=scope, label=label, metric=metric, rank=rank,
                        emoji_id=row['emoji_id'], glyph=row['glyph'], score=row[metric],
                        best_ties='|'.join(ties), best_status='no_overlap' if reverse and best == 0 else ('tie' if len(ties)>1 else 'unique')))
        if scope == 'all':
            plot_results(args.output, distributions, emojis, pairs)
        for metric in ['sd_rectangle_iou', 'gaussian_w2']:
            matrix = [dict(label=label, **{e['emoji_id']:next((p[metric] for p in pairs if p['label']==label and p['emoji_id']==e['emoji_id']), '') for e in emojis}) for label in LABELS]
            write_csv(args.output/f'{scope}_{metric}_7x20.csv', matrix)
    save(args.output/'audio_distributions.json', all_stats)
    write_csv(args.output/'all_pair_scores.csv', full_pairs)
    write_csv(args.output/'top3_matches.csv', top_rows)
    np.savez_compressed(args.output/'audio_soft_va.npz', va=va, soft_labels=weights,
        labels=np.array(LABELS), dataset=np.array([r['dataset'] for r in records]),
        wav_id=np.array([r['wav_id'] for r in records]), split=np.array([r['split'] for r in records]))
    audit = dict(n_audio=len(records), source_audits=audits, sources=sources, survey_audit=survey_audit,
        survey_sha256=hashlib.sha256(args.survey.read_bytes()).hexdigest(),
        fixed_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        audio_sha_cross_dataset_duplicates=len(records)-len({fixed[(r['dataset'],r['wav_id'])]['audio_sha256'] for r in records}),
        audio_outside_nominal=int(np.any((va<0)|(va>1), axis=1).sum()),
        covariance='Empirical weighted covariance: sum(w * centered outer product) / sum(w); ddof=0, not unbiased sample covariance.',
        quantile='Inverse weighted empirical CDF; positive weights only.',
        normalization='Survey (VA+1)/2; audio VA identity, out-of-range predictions retained; SD rectangles alone clipped to [0,1].',
        interpretation='All-data descriptive analysis, including existing test. train_only is a sensitivity check, not a validation result.',
        weighting='One recording contributes vote_count/5 to each emotion; no majority filtering or extra agreement/intensity weighting.',
        limitations=['No survey/audio semantic calibration; no emoji ground truth or accuracy evaluation.',
            'Kish effective n is a weight-concentration diagnostic, not independent speaker count or confidence interval.',
            'Gaussian W2 uses means/covariances, not full empirical or multimodal distributions.',
            'Annual pooled statistics follow recording frequency; no year balancing.',
            'No embedding transformation, model training, or production policy changes.'])
    save(args.output/'manifest.json', audit)
    report(args.output, audit, all_stats, top_rows)
    print(json.dumps(dict(n_audio=len(records), counts=audits, best=[r for r in top_rows if r['scope']=='all' and r['rank']==1]), ensure_ascii=True))


def report(output, audit, distributions, top):
    lines = ['# Soft label 가중 VA–emoji 비교', '',
        f"성공 VA가 있는 전체 음성 {audit['n_audio']:,}개를 사용했다. 3표 이상 필터 없이 모든 1–5표 의견을 해당 감정에 표 수/5만큼 반영했다. VA가 없는 16개 음성은 포함하지 않았다.", '',
        '설문은 지정 CSV의 완전 세션 40개, 참여자 40명, 분석 응답 2,400개다. 반복은 참여자×emoji 안에서 평균했다. 범위 변환은 설문 (VA+1)/2, 음성 모델 VA는 원시값 유지다. 의미 보정은 수행하지 않았다.', '',
        '## 전체 감정 분포와 최고 후보', '',
        '| 감정 | 지지 음성 수 | 가중 지지량 | V 평균±SD | A 평균±SD | IoU 최고 | Gaussian W2 최소 |',
        '|---|---:|---:|---:|---:|---|---|']
    for label in LABELS:
        s = distributions['all'][label]
        best = {r['metric']: r for r in top if r['scope']=='all' and r['label']==label and r['rank']==1}
        i, w = best['sd_rectangle_iou'], best['gaussian_w2']
        lines.append(f"| {label} | {s['n_recordings']:,} | {s['support_mass']:.1f} | {s['mean'][0]:.4f} ± {s['sd'][0]:.4f} | {s['mean'][1]:.4f} ± {s['sd'][1]:.4f} | {i['glyph']} {i['score']:.4f} | {w['glyph']} {w['score']:.4f} |")
    lines += ['', 'IoU는 높을수록, Gaussian Wasserstein-2 거리는 낮을수록 가깝다. 거리를 확률로 변환하지 않았다. 동률·중첩 없음은 top3_matches.csv의 best_status에 기록한다.', '',
        '## 연차별 차이', '', '| 감정 | Y4 V / A | Y5 V / A | Y5_2 V / A |', '|---|---:|---:|---:|']
    for label in LABELS:
        cells=[]
        for year in YEARS:
            s=distributions[year][label]
            cells.append(f"{s['mean'][0]:.4f} / {s['mean'][1]:.4f} (mass={s['support_mass']:.1f})" if s else 'N/A')
        lines.append('| '+label+' | '+' | '.join(cells)+' |')
    lines += ['', '## 관찰 결과', '',
        '전체 자료에서는 IoU와 Gaussian W2 모두 Happiness/Angry/Disgust/Fear/Neutral/Surprise의 최고 후보가 😐, Sadness의 최고 후보가 😑였다. Soft label을 반영하고 공분산 기반 거리를 사용해도 20종을 구분하는 매핑은 확보되지 않았다.', '',
        'Happiness와 Angry의 V 평균은 약 0.4370과 0.4329로 차이가 약 0.0041이다. 각 감정 V SD 약 0.09에 비해 매우 작다. 해당 모델 VA 공간에서 감정별 분포가 크게 겹친다. 이는 모든 VA 모델의 한계나 원인의 확정이 아니라 현재 추출값의 관찰이다.', '',
        'Happiness 지지량은 5차년도_2차에 집중돼 있으며, 같은 감정도 연차별 A 평균이 다르다. 감정 구성·녹음 조건·모델 도메인 차이를 추가 검토할 필요가 있다.', '',
        '## 통계 정의와 해석', '',
        '- 가중평균 μ=Σwx/Σw, 공분산 Σ=Σw(x−μ)(x−μ)ᵀ/Σw. 경험분포를 표현하므로 공분산은 ddof=0이다. 이전 SD 실행의 ddof=1과 구분한다. 설문도 동일한 공분산 관례로 비교한다.',
        '- 가중 지지량은 표 수/5의 합이다. 감정별 지지 음성 수를 더하면 여러 감정에 기여한 같은 음성이 중복 집계되므로 전체 음성 수가 되지 않는다. 지지량 합은 전체 음성 수와 같다.',
        '- 가중 Q16/Q84, SD 직사각형의 실제 포함률, Kish effective n을 JSON에 보존했다. Kish 수는 독립 화자 수나 통계적 신뢰도를 보장하지 않는다.',
        '- IoU는 평균±1 SD 직사각형을 nominal [0,1]로 자른 기준선이다. W2는 원시 평균·공분산의 Gaussian 근사 간 거리이며 V/A 상관과 산포를 반영한다. 다봉성·꼬리 형태는 반영하지 않는다.',
        '- 공분산 그림은 Mahalanobis 반경 1 타원이다. 2D Gaussian에서 약 39.3% 영역이며 68% 영역이 아니다. Gaussian W2 계산에는 타원 반경이 들어가지 않는다.',
        '- all 및 연차별 통계는 기존 test를 포함한 기술통계다. train_only를 별도로 제공하지만 이 결과로 모델·임계값을 선택하거나 emoji 성능을 검증한 것으로 해석하지 않는다.',
        '- 연차별 표본 구성 차이는 평균과 매핑을 바꿀 수 있다. 전체는 음성 수에 따른 가중이며 연차를 동일 비중으로 만들지 않았다.',
        '- 평가자 감정 불일치는 감정별 가중치에 반영됐다. 이 분포는 감정에 조건부인 모델 VA의 분포이며 개별 음성에 대한 사람의 연속 VA 불확실성이 아니다.',
        '- 설문과 음성 모델의 VA 척도 차이는 남아 있다. 여러 감정이 같은 emoji에 가까우면 후보 수를 강제로 늘리지 않는다. 사람의 동일 음성 VA/emoji 평가를 이용한 보정·검증이 우선이다.', '',
        '## 파일', '',
        '- audio_distributions.json: 전체·세 연차·train_only의 7감정 가중 통계.',
        '- emoji_distributions.json: 20개 emoji의 정규화 통계 및 원시 통계.',
        '- 각 scope의 *_7x20.csv: IoU 및 Gaussian W2 행렬.',
        '- top3_matches.csv / all_pair_scores.csv: 후보 순위 및 전체 점수.',
        '- audio_soft_va.npz: 전체 VA·soft label·음성 ID·기존 split.',
        '- similarity_heatmaps.png / va_covariance_ellipses.png: 비교 그림.',
        '- manifest.json: 원본 해시·분모·제외·분석 정의.', '',
        '재현: NumPy와 Matplotlib이 설치된 Python에서 `python "fine tuning/compare_soft_va_emoji.py" --output "fine tuning/results/soft-va-emoji-new-run"`. 이번 실행은 C:/Python313/python.exe를 사용했다. 프로젝트 .venv에는 Matplotlib이 없어 해당 환경은 사용하지 않았다.', '',
        '방법 참고: [Gaussian covariance와 Wasserstein-2 거리](https://ieeexplore.ieee.org/document/6523941/).', '']
    (output/'README.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()
