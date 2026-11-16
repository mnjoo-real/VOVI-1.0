"""Seven-label descriptive VA statistics stratified by the five annotator votes.

Reads existing frozen inference only. No model run, fitting or threshold selection.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
YEARS = ['4차년도', '5차년도', '5차년도_2차']
LABELS = ['happiness', 'angry', 'disgust', 'fear', 'neutral', 'sadness', 'surprise']


def describe(group):
    out = {'n_recordings': len(group)}
    for axis in ['valence', 'arousal']:
        values = group[axis]
        out.update({f'{axis}_{key}': value for key, value in {
            'mean': values.mean(), 'sd': values.std(ddof=1), 'median': values.median(),
            'p05': values.quantile(.05), 'p25': values.quantile(.25),
            'p75': values.quantile(.75), 'p95': values.quantile(.95)}.items()})
    out['matching_rater_intensity_mean'] = group.matching_intensity.mean()
    return out


def table(frame):
    lines = ['| Label | n | V mean ± SD | V median [P25, P75] | A mean ± SD | A median [P25, P75] |',
             '|---|---:|---:|---:|---:|---:|']
    for label in LABELS:
        r = frame[frame.label == label].iloc[0]
        def value(axis):
            sd = f"{r[axis+'_sd']:.3f}" if pd.notna(r[axis+'_sd']) else 'N/A'
            return f"{r[axis+'_mean']:.3f} ± {sd} | {r[axis+'_median']:.3f} [{r[axis+'_p25']:.3f}, {r[axis+'_p75']:.3f}]"
        lines.append(f"| {label.title()} | {int(r.n_recordings):,} | {value('valence')} | {value('arousal')} |")
    return lines


def main():
    output = ROOT/'results/va-g4/label-statistics-2026-10-15'
    output.mkdir(exist_ok=True)
    rows, sources, audit, patterns = [], [], [], []
    for year in YEARS:
        path = ROOT/'results/va-g4'/year/'va_records.jsonl'
        sources.append(dict(dataset=year, file=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        ids, statuses = set(), Counter()
        for line in path.read_text(encoding='utf-8').splitlines():
            record = json.loads(line)
            assert record['wav_id'] not in ids, 'Duplicate recording within dataset'
            ids.add(record['wav_id'])
            counts = Counter(record['votes'])
            assert len(record['votes']) == len(record['intensities']) == 5
            assert all(counts[k] == record['vote_counts'][k] for k in LABELS)
            prediction = record['prediction']; statuses[prediction['status']] += 1
            if prediction['status'] != 'ok':
                continue
            assert all(np.isfinite(prediction[k]) for k in ['valence', 'arousal'])
            nonneutral = [k for k, n in counts.items() if k != 'neutral' and n]
            clean = len(nonneutral) <= 1
            clean_label = nonneutral[0] if nonneutral else 'neutral'
            top = max(counts.values())
            winners = [k for k, n in counts.items() if n == top]
            majority = winners[0] if top >= 3 else None
            # Explicitly distinguish strict majority, unique plurality, and ties.
            plurality = winners[0] if len(winners) == 1 else None
            for label in LABELS:
                support = counts[label]
                matching = [v for k, v in zip(record['votes'], record['intensities']) if k == label]
                rows.append(dict(dataset=year, wav_id=record['wav_id'], label=label,
                    votes=support, clean=clean, clean_label=clean_label, majority=majority,
                    plurality=plurality, tied=len(winners)>1,
                    valence=prediction['valence'], arousal=prediction['arousal'],
                    matching_intensity=float(np.mean(matching)) if matching else np.nan,
                    pattern=record['vote_pattern']))
        audit.append(dict(dataset=year, n_source=len(ids), **dict(statuses)))
    frame = pd.DataFrame(rows)
    stats, weighted = [], []
    for scope, group in [('all', frame), *[(y, frame[frame.dataset == y]) for y in YEARS]]:
        for label in LABELS:
            sub = group[group.label == label]
            pure = sub[sub.clean] if label == 'neutral' else sub[sub.clean & (sub.clean_label == label)]
            primary = pure[pure.votes >= (5 if label == 'neutral' else 3)]
            for policy, sample in [
                ('clean_representative', primary),
                ('strict_majority_including_mixed', sub[sub.majority == label]),
                ('unanimous', sub[sub.votes == 5])]:
                stats.append(dict(dataset=scope, label=label, policy=policy, votes=None, **describe(sample)))
            for votes in range(1, 6):
                sample = pure[pure.votes == votes]
                stats.append(dict(dataset=scope, label=label, policy='clean_exact_support', votes=votes, **describe(sample)))
                sample = sub[sub.votes == votes]
                stats.append(dict(dataset=scope, label=label, policy='all_exact_support_including_mixed', votes=votes, **describe(sample)))
            sample = sub[sub.votes > 0]
            weights = sample.votes.to_numpy()/5
            weighted.append(dict(dataset=scope, label=label, n_recordings=len(sample),
                support_weight_sum=float(weights.sum()),
                **{axis+'_vote_weighted_mean': float(np.average(sample[axis], weights=weights)) if len(sample) else None for axis in ['valence', 'arousal']}))
        unique = group[group.label == 'neutral']
        for pattern, sample in unique.groupby('pattern'):
            description = describe(sample)
            description.pop('matching_rater_intensity_mean')
            patterns.append(dict(dataset=scope, pattern=pattern, **description))
    stats = pd.DataFrame(stats)
    stats.to_csv(output/'label_va_statistics.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(weighted).to_csv(output/'vote_weighted_sensitivity.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(patterns).to_csv(output/'exact_vote_pattern_statistics.csv', index=False, encoding='utf-8-sig')
    unique = frame[frame.label == 'neutral']
    summary = dict(date='2026-10-15', sources=sources, source_counts=audit,
        n_ok=len(unique), n_clean=int(unique.clean.sum()), n_mixed=int((~unique.clean).sum()),
        n_strict_majority=int(unique.majority.notna().sum()),
        n_unique_plurality_without_majority=int((unique.plurality.notna() & unique.majority.isna()).sum()),
        n_top_ties=int(unique.tied.sum()),
        unit='One recording, not one annotator row. Weighted sums are support mass, not independent sample size.',
        prediction_space='Frozen audEERING raw VA, unmodified; not survey neutral-relative VA.',
        limitations=['No continuous VA truth or speaker-independent uncertainty estimates.',
                     'Pooled results reflect unequal year and class composition.',
                     'Agreement is label support; matching-rater intensity is a separate ordinal rating.'])
    assert summary['n_strict_majority'] + summary['n_unique_plurality_without_majority'] + summary['n_top_ties'] == summary['n_ok']
    assert stats[(stats.dataset == 'all') & (stats.policy == 'strict_majority_including_mixed')].n_recordings.sum() == summary['n_strict_majority']
    (output/'manifest.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    lines = ['# 7 label별 VA 통계 — 2026-10-15', '',
        '4차년도·5차년도·5차년도_2차의 기존 frozen audEERING 추출 결과를 분석했다. VA 재추론이나 학습은 수행하지 않았다.', '',
        '## 집계 기준', '',
        '- 음성 하나가 한 관측치다. 평가자 5행을 독립 측정 5개로 세지 않는다.',
        '- 대표 집단: 단일 비중립 감정+Neutral 조합 중 해당 감정 3/5 이상; Neutral은 5/5. 복합 비중립 감정은 별도 통계로 보존한다.',
        '- 3/5·4/5·5/5를 분리하고, 1/5·2/5는 소수 지지도 진단으로 남긴다. Neutral 4 + Angry 1을 Angry 대표 집단에 넣지 않는다.',
        '- 모든 응답 조합의 엄격한 다수결(3/5 이상) 통계와 label별 표 수 통계를 함께 저장한다. 2–2–1 동률 및 2–1–1–1 단독 최다는 대표/다수결에 넣지 않는다.',
        '- 전체 복합 감정도 포함한 vote-weighted 평균은 민감도 분석이다. 가중치=해당 label 표 수/5이며 표 수가 감정 세기나 VA 정답이라는 뜻이 아니다.',
        '- matching_rater_intensity_mean은 해당 label을 선택한 평가자의 0/1/2 세기 평균을 음성별로 구한 뒤 평균한 별도 기술통계다.',
        '- SD는 음성 간 표본 SD, P25/P75는 분포 사분위수다. 화자/세션 ID가 없어 독립표본 CI나 유의확률을 일반화 근거로 제시하지 않는다.',
        '- 아래 V/A는 모델 원시값이다. 설문의 😐 zero-base 좌표와 직접 겹치거나 0.5를 중립 기준으로 가정하지 않는다.', '',
        '## 입력과 분모', '', '| dataset | CSV records | VA ok | missing/error |', '|---|---:|---:|---:|']
    for row in audit:
        lines.append(f"| {row['dataset']} | {row['n_source']:,} | {row.get('ok',0):,} | {row['n_source']-row.get('ok',0):,} |")
    lines += ['', f"총 성공 {summary['n_ok']:,}개; clean {summary['n_clean']:,}개; mixed {summary['n_mixed']:,}개. 엄격한 다수결 {summary['n_strict_majority']:,}개; 다수결 없는 단독 최다 {summary['n_unique_plurality_without_majority']:,}개; 최다 동률 {summary['n_top_ties']:,}개.", '', '## 대표 집단: 전체 및 연차별', '']
    for scope in ['all', *YEARS]:
        lines += ['### '+scope, ''] + table(stats[(stats.dataset == scope) & (stats.policy == 'clean_representative')]) + ['']
    lines += ['## 표 수별 비교: clean 집단, 전체 연차', '',
              '| label | votes/5 | n | matching intensity | V mean | A mean |',
              '|---|---:|---:|---:|---:|---:|']
    for _, r in stats[(stats.dataset == 'all') & (stats.policy == 'clean_exact_support') & (stats.n_recordings > 0)].iterrows():
        lines.append(f"| {r.label} | {int(r.votes)}/5 | {int(r.n_recordings):,} | {r.matching_rater_intensity_mean:.3f} | {r.valence_mean:.3f} | {r.arousal_mean:.3f} |")
    lines += ['', '## 복합 감정 포함 엄격한 다수결: 전체', ''] + table(stats[(stats.dataset == 'all') & (stats.policy == 'strict_majority_including_mixed')])
    lines += ['', '## 주요 관찰', '',
        '- Happiness와 Angry의 전체 V 평균 차이는 약 0.012로 음성 간 SD(약 0.085–0.093)보다 작다. 5차년도_2차에서는 V 평균이 Happiness 0.453, Angry 0.454로 거의 같다. 현재 V만으로 두 label을 분리하기 어렵다.',
        '- A 평균은 대표 집단에서 Surprise 0.490, Angry 0.482, Happiness 0.476, Disgust 0.460, Fear 0.426, Neutral 0.376, Sadness 0.333 순이지만 분포 SD가 크므로 순서가 개별 발화 분류를 보장하지 않는다.',
        '- Angry는 clean 3표→5표에서 A 평균 0.418→0.495, 해당 감정 평가 세기 1.141→1.479다. Happiness A는 0.432→0.509다. 반면 Sadness의 평가 세기는 1.121→1.405로 높아져도 A는 0.339→0.334다. 합의도와 A 사이에 공통 단조 규칙을 두지 않는다.',
        '- Happiness 대표 2,632개 중 2,587개(98.3%)가 5차년도_2차다. 5차년도 Neutral은 3개, Surprise는 1개뿐이다. n=1의 SD는 N/A이며, 작은 집단의 평균으로 경계를 정하지 않는다.',
        '- 복합 감정 포함 다수결 표와 clean 표는 서로 다른 모집단 요약이다. 예를 들어 다수결 Neutral은 5,455개, 만장일치 Neutral은 552개로 분모부터 다르다.', '',
        '## 해석과 산출물', '',
        '합의도가 높아지면 모든 감정의 A가 같은 방향으로 변한다는 규칙을 두지 않는다. 연차별 n과 분포를 먼저 확인한다. 기존 중간 점검의 상관·분포 비교는 [interim-review](../interim-review/README.md)를 참고한다.', '',
        '- `label_va_statistics.csv`: 전체/연차별, 대표·만장일치·엄격 다수결·clean 1–5표·mixed 포함 1–5표. 평균/SD/중앙값/P05/P25/P75/P95 및 평가 세기.',
        '- `vote_weighted_sensitivity.csv`: 전체 조합을 포함한 label 지지도 가중 평균.',
        '- `exact_vote_pattern_statistics.csv`: 정확한 5표 조합별 VA 통계.',
        '- `manifest.json`: 원본 해시·분모·분석 단위.',
        '- `label_va_by_year.png`: 대표 집단의 label별 평균과 분포 SD.', '',
        '재현: 저장소 루트에서 `python "fine tuning/summarize_label_va.py"`', '']
    (output/'README.md').write_text('\n'.join(lines), encoding='utf-8')
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharex=True, sharey=True)
    for ax, year, alias in zip(axes, YEARS, ['Y4', 'Y5', 'Y5_2']):
        sub = stats[(stats.dataset == year) & (stats.policy == 'clean_representative')]
        for i, label in enumerate(LABELS):
            r = sub[sub.label == label].iloc[0]
            if not r.n_recordings:
                continue
            ax.errorbar(r.valence_mean, r.arousal_mean, xerr=r.valence_sd, yerr=r.arousal_sd,
                        fmt='o', color=plt.get_cmap('tab10')(i), alpha=.65, capsize=2,
                        label=f'{label} (n={int(r.n_recordings):,})')
        ax.set(title=alias, xlabel='Raw model valence', xlim=(.2, .7), ylim=(.05, .8))
        ax.grid(alpha=.2); ax.legend(fontsize=7)
    axes[0].set_ylabel('Raw model arousal')
    fig.suptitle('Clean representatives | nonneutral >=3/5, neutral 5/5 | mean ± SD (not CI)')
    fig.tight_layout(); fig.savefig(output/'label_va_by_year.png', dpi=160); plt.close(fig)
    print(json.dumps(summary, ensure_ascii=True, indent=2))
    print(stats[(stats.dataset == 'all') & (stats.policy == 'clean_representative')][['label','n_recordings','valence_mean','valence_sd','arousal_mean','arousal_sd']].to_string(index=False))


if __name__ == '__main__':
    main()
