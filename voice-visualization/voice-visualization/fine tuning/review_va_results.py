"""Descriptive audit of frozen VA exports; no thresholds or training are fitted."""
from pathlib import Path
import argparse
import hashlib
import json
import math
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LABELS = ['neutral', 'angry', 'sadness', 'disgust', 'happiness', 'fear', 'surprise']
AXES = ['valence', 'arousal', 'dominance']


def auc_positive(a, b):
    """P(a > b) + 0.5 P(a == b), with no optimized cutoff."""
    a, b = np.asarray(a), np.asarray(b)
    if not len(a) or not len(b):
        return None
    ranks = rankdata(np.concatenate([a, b]))
    return float((ranks[:len(a)].sum() - len(a)*(len(a)+1)/2)/(len(a)*len(b)))


def rho(x, y):
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return float(spearmanr(x, y).statistic)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path(__file__).parent/'results/va-g4')
    args = parser.parse_args()
    output = args.results/'interim-review'
    output.mkdir(exist_ok=True)
    rows, sources, missing = [], [], []
    for folder in sorted(p for p in args.results.iterdir() if p.is_dir() and (p/'va_records.jsonl').exists()):
        path = folder/'va_records.jsonl'
        sources.append({'dataset': folder.name, 'file': str(path),
                        'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                record = json.loads(line)
                prediction = record['prediction']
                if prediction['status'] != 'ok':
                    missing.append({'dataset': folder.name, 'wav_id': record['wav_id'],
                                    'status': prediction['status']})
                    continue
                assert all(math.isfinite(prediction[k]) for k in AXES)
                clean = record['nonneutral_distinct'] <= 1
                label = ('neutral' if record['nonneutral_distinct'] == 0
                         else record['single_nonneutral_label'] if clean else None)
                support = record['vote_counts'][label] if clean else None
                rows.append({
                    'dataset': folder.name, 'wav_id': record['wav_id'],
                    **{k: prediction[k] for k in AXES},
                    'duration_seconds': prediction['duration_seconds'],
                    'audio_sha256': prediction['audio_sha256'],
                    'group': record['group'], 'clean': clean, 'clean_label': label,
                    'support': support,
                    'intensity_all': record['intensity_mean_all_raters'],
                    'intensity_matching': record['intensity_mean_by_label'].get(label),
                    'majority_label': record['majority_label'],
                    'outside': any(not 0 <= prediction[k] <= 1 for k in AXES),
                })
    frame = pd.DataFrame(rows)
    frame['dataset_alias'] = frame['dataset'].map(dict(zip(sorted(frame.dataset.unique()), ['Y4', 'Y5', 'Y5_2'])))
    clean = frame[frame.clean]
    # Neutral 4 + Angry 1 stays majority neutral. Support 1/2 is diagnostic only.
    majority = clean[(clean.clean_label == 'neutral') | (clean.support >= 3)]
    desc = []
    for scope, sub in [('all', frame), *[(k, g) for k, g in frame.groupby('dataset')]]:
        for axis in AXES:
            v = sub[axis]
            desc.append({'dataset': scope, 'axis': axis, 'n': len(v), 'mean': v.mean(),
                         'std': v.std(), 'min': v.min(), 'p05': v.quantile(.05),
                         'p25': v.quantile(.25), 'median': v.median(),
                         'p75': v.quantile(.75), 'p95': v.quantile(.95), 'max': v.max(),
                         'below_zero': int((v < 0).sum()), 'above_one': int((v > 1).sum())})
    pd.DataFrame(desc).to_csv(output/'va_distribution.csv', index=False, encoding='utf-8-sig')
    stats = []
    for scope, sub in [('all', clean), *[(k, g) for k, g in clean.groupby('dataset')]]:
        for (label, support), group in sub.groupby(['clean_label', 'support']):
            row = {'dataset': scope, 'label': label, 'support': int(support), 'n': len(group),
                   'mean_intensity_all': group.intensity_all.mean(),
                   'mean_intensity_matching': group.intensity_matching.mean()}
            for axis in AXES:
                for name, value in [('mean', group[axis].mean()), ('median', group[axis].median()),
                                    ('p25', group[axis].quantile(.25)), ('p75', group[axis].quantile(.75))]:
                    row[f'{axis}_{name}'] = value
            stats.append(row)
    pd.DataFrame(stats).to_csv(output/'clean_support_statistics.csv', index=False, encoding='utf-8-sig')
    correlations = []
    for scope, sub in [('all', clean), *[(k, g) for k, g in clean.groupby('dataset')]]:
        for label, group in sub[sub.clean_label != 'neutral'].groupby('clean_label'):
            row = {'dataset': scope, 'label': label, 'n': len(group)}
            for predictor in ['support', 'intensity_matching']:
                for outcome in ['intensity_matching', 'valence', 'arousal']:
                    if predictor != outcome:
                        row[f'{predictor}_vs_{outcome}_rho'] = rho(group[predictor], group[outcome])
            correlations.append(row)
    pd.DataFrame(correlations).to_csv(output/'clean_correlations.csv', index=False, encoding='utf-8-sig')
    comparisons = []
    for scope, sub in [('all', majority), *[(k, g) for k, g in majority.groupby('dataset')]]:
        neutral = sub[sub.clean_label == 'neutral']
        for label in LABELS[1:]:
            group = sub[sub.clean_label == label]
            row = {'dataset': scope, 'label': label, 'n': len(group), 'neutral_n': len(neutral)}
            for axis in ['valence', 'arousal']:
                row[f'{axis}_median'] = group[axis].median()
                row[f'{axis}_vs_neutral_auc'] = auc_positive(group[axis], neutral[axis])
            comparisons.append(row)
    pd.DataFrame(comparisons).to_csv(output/'clean_vs_neutral.csv', index=False, encoding='utf-8-sig')
    pairs = []
    for scope, sub in [('all', majority), *[(k, g) for k, g in majority.groupby('dataset')]]:
        for left, right in combinations(LABELS, 2):
            a, b = sub[sub.clean_label == left], sub[sub.clean_label == right]
            pairs.append({'dataset': scope, 'left': left, 'right': right,
                          'left_n': len(a), 'right_n': len(b),
                          **{f'{k}_p_left_greater': auc_positive(a[k], b[k]) for k in ['valence', 'arousal']}})
    pd.DataFrame(pairs).to_csv(output/'clean_pairwise_ranks.csv', index=False, encoding='utf-8-sig')
    # Sensitivity check: include clean majority-neutral recordings with minor votes.
    sensitivity = []
    for scope, sub in [('all', clean), *[(k, g) for k, g in clean.groupby('dataset')]]:
        neutral = sub[sub.majority_label == 'neutral']
        for label in LABELS[1:]:
            group = sub[(sub.clean_label == label) & (sub.support >= 3)]
            sensitivity.append({'dataset': scope, 'label': label, 'n': len(group),
                                'neutral_n': len(neutral),
                                **{f'{k}_vs_neutral_auc': auc_positive(group[k], neutral[k]) for k in ['valence', 'arousal']}})
    pd.DataFrame(sensitivity).to_csv(output/'majority_neutral_sensitivity.csv', index=False, encoding='utf-8-sig')
    frame.groupby(['dataset', 'group']).size().rename('n').to_csv(output/'group_counts.csv', encoding='utf-8-sig')
    duplicates = frame[frame.duplicated('audio_sha256', keep=False)]
    duplicates[['dataset', 'wav_id', 'audio_sha256']].to_csv(output/'duplicate_audio_hashes.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(missing).to_csv(output/'non_ok_records.csv', index=False, encoding='utf-8-sig')

    plt.rcParams.update({'font.size': 10, 'figure.dpi': 130})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True)
    for ax, (year, sub) in zip(axes, frame.groupby('dataset_alias', sort=False)):
        image = ax.hexbin(sub.valence, sub.arousal, gridsize=45, mincnt=1,
                          bins='log', extent=(0, 1, -.15, 1), cmap='viridis', vmin=1, vmax=500)
        ax.set(title=f'{year}: n={len(sub):,}', xlabel='Valence', xlim=(0, 1), ylim=(-.15, 1))
        ax.axhline(0, color='gray', lw=.6)
    axes[0].set_ylabel('Arousal')
    fig.colorbar(image, ax=axes, label='Recordings per hexagon (log scale)', shrink=.8)
    fig.suptitle('Frozen model VA: all matched recordings; no clipping')
    fig.savefig(output/'va_by_year.png', bbox_inches='tight'); plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(11, 8))
    for axis, ax in zip(['valence', 'arousal'], axes):
        groups = [majority.loc[majority.clean_label == label, axis].values for label in LABELS]
        ax.boxplot(groups, tick_labels=[f'{label}\nn={len(g):,}' for label, g in zip(LABELS, groups)],
                   showfliers=False, whis=(5, 95))
        ax.set_ylabel(axis.title()); ax.grid(axis='y', alpha=.2)
    fig.suptitle('Clean groups only: nonneutral support >=3/5; neutral =5/5\nBoxes: IQR; whiskers: 5th-95th percentiles (descriptive, not validation)')
    fig.tight_layout(); fig.savefig(output/'clean_label_distributions.png'); plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for label, ax in zip(LABELS[1:], axes.flat):
        group = clean[clean.clean_label == label].groupby('support')
        for axis in ['valence', 'arousal']:
            means = group[axis].mean()
            ax.plot(means.index, means.values, 'o-', label=axis)
        ax.set(title=label, xticks=range(1, 6), xlabel='Nonneutral vote count', ylabel='Mean prediction')
        ax.grid(alpha=.2); ax.legend()
    fig.suptitle('Clean emotion + neutral combinations: support 1/2 stays majority neutral\nPooled exploratory means; see per-year CSV before interpreting trends')
    fig.tight_layout(); fig.savefig(output/'support_va_trends.png'); plt.close(fig)

    result = {
        'phase': 'exploratory descriptive review; no thresholds, split or weights fitted',
        'n_ok': len(frame), 'n_non_ok': len(missing), 'audio_hours': frame.duration_seconds.sum()/3600,
        'n_clean': len(clean), 'n_mixed': len(frame)-len(clean),
        'n_clean_majority': len(majority),
        'n_outside_zero_one': int(frame.outside.sum()),
        'duplicate_hash_rows': len(duplicates),
        'duplicate_hash_groups': int(duplicates.audio_sha256.nunique()),
        'axis_duration_spearman': {k: rho(frame.duration_seconds, frame[k]) for k in AXES},
        'sources': sources,
        'limitations': ['No continuous VA ground truth or Korean accuracy measured.',
                        'No speaker/session identifiers; observations may be dependent.',
                        'Whole-dataset inspection is exploratory; a later random holdout is not untouched.',
                        'Pooled trends may reflect year, speaker, text or recording differences.',
                        'Neutral comparison uses unanimous neutral, not all majority-neutral recordings.',
                        'Matching-rater intensity is ordinal; reported means/correlations are descriptive.'],
    }
    (output/'review_summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=True, indent=2))
    print('\nCLEAN SUPPORT CORRELATIONS (all years)')
    print(pd.DataFrame(correlations).query("dataset == 'all'").to_string(index=False))
    print('\nCLEAN VS NEUTRAL (all years)')
    print(pd.DataFrame(comparisons).query("dataset == 'all'").to_string(index=False))


if __name__ == '__main__':
    main()
