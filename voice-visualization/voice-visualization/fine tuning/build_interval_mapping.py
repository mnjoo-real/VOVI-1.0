"""Reproducible exploratory SD rectangles; no inference or production-policy change."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'results/embedding-7emotion-2026-10-15'


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def stats(values, k=1):
    x = np.asarray(values, dtype=float)
    if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError('At least two finite independent units required for SD')
    mean, sd = x.mean(0), x.std(0, ddof=1)
    lo, hi = mean-k*sd, mean+k*sd
    return dict(n=len(x), mean=mean.tolist(), sd=sd.tolist(),
                low=lo.tolist(), high=hi.tolist(),
                q16=np.quantile(x, .16, axis=0).tolist(),
                q84=np.quantile(x, .84, axis=0).tolist(),
                covariance=np.cov(x, rowvar=False).tolist() if x.shape[1] == 2 else None,
                empirical_rectangle_coverage=float(np.mean(np.all((x >= lo) & (x <= hi), axis=1))))


def rectangle_iou(a, b):
    al, ah, bl, bh = [np.asarray(v, float) for v in (a['low'], a['high'], b['low'], b['high'])]
    intersection = float(np.prod(np.maximum(0, np.minimum(ah, bh)-np.maximum(al, bl))))
    union = float(np.prod(ah-al) + np.prod(bh-bl) - intersection)
    return intersection/union if union > 0 else 0.0


def rank_emojis(interval, emojis):
    ranked = sorted([(rectangle_iou(interval, e), e['emoji_id']) for e in emojis],
                    key=lambda pair: (-pair[0], pair[1]))
    best = ranked[0][0]
    ties = [eid for score, eid in ranked if best > 0 and abs(score-best) < 1e-12]
    return dict(emoji_id=ties[0] if len(ties) == 1 else None,
                status='no_overlap' if best == 0 else ('tie' if len(ties) > 1 else 'mapped'),
                best_iou=best, tied_emoji_ids=ties,
                ranking=[dict(emoji_id=eid, iou=score) for score, eid in ranked])


def survey_intervals(path, k):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    sessions = defaultdict(list)
    for r in rows:
        sessions[r['session_id']].append(r)
    complete = {sid for sid, rs in sessions.items()
                if len(rs) == 80 and {int(r['trial_index']) for r in rs} == set(range(80))}
    groups = defaultdict(list)
    glyphs = {}
    for r in rows:
        if r['session_id'] in complete and r['included_in_analysis'].lower() == 'true' and r['is_warmup'].lower() == 'false':
            raw = np.array([float(r['valence']), float(r['arousal'])])
            if not np.isfinite(raw).all() or np.any(np.abs(raw) > 1):
                raise ValueError('Invalid survey VA')
            groups[(r['emoji_id'], r['participant_code'])].append(raw)
            glyphs[r['emoji_id']] = r['emoji_glyph']
    byemoji = defaultdict(list)
    for (eid, participant), values in groups.items():
        # Repetitions and repeat sessions are not independent participants.
        byemoji[eid].append(np.mean(values, axis=0))
    if len(byemoji) != 20:
        raise ValueError(f'Expected 20 emojis, got {len(byemoji)}')
    result = []
    for eid, values in sorted(byemoji.items()):
        raw = stats(values, k)
        normalized = stats((np.asarray(values)+1)/2, k)
        # Clip only display/matching rectangles to the common nominal domain.
        normalized['low'] = np.clip(normalized['low'], 0, 1).tolist()
        normalized['high'] = np.clip(normalized['high'], 0, 1).tolist()
        result.append(dict(emoji_id=eid, glyph=glyphs[eid], raw=raw, **normalized))
    return result, dict(total_rows=len(rows), complete_sessions=len(complete),
                        analysis_trials=sum(map(len, groups.values())), participants=len({p for _, p in groups}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--survey', type=Path, default=ROOT.parents[2]/'emotion-survey/emotion-survey/results/vovi-va-2026-10-14.csv')
    parser.add_argument('--output', type=Path, default=ROOT/'results/interval-mapping-2026-10-21')
    parser.add_argument('--k', type=float, default=1)
    args = parser.parse_args()
    if not np.isfinite(args.k) or args.k <= 0:
        raise ValueError('k must be finite and positive')
    args.output.mkdir(parents=True, exist_ok=False)
    emojis, audit = survey_intervals(args.survey, args.k)
    save(args.output/'emoji_intervals.json', emojis)
    manifest = BASE/'baseline_split_manifest.jsonl'
    rows = [json.loads(line) for line in manifest.read_text(encoding='utf-8').splitlines()]
    selected = [r for r in rows if max(Counter(r['votes']).values()) >= 3]
    vectors = []
    cache = BASE/'cache/embeddings.sqlite'
    db = sqlite3.connect(f'{cache.resolve().as_uri()}?mode=ro', uri=True)
    try:
        identity = json.loads(db.execute("SELECT value FROM identity WHERE key='identity'").fetchone()[0])
        if identity['split_manifest_sha256'] != hashlib.sha256(manifest.read_bytes()).hexdigest():
            raise ValueError('Embedding cache manifest mismatch')
        for r in selected:
            found = db.execute('SELECT audio_sha256,vector FROM embeddings WHERE dataset=? AND wav_id=?', (r['dataset'], r['wav_id'])).fetchone()
            if found is None or found[0] != r['audio_sha256']:
                raise ValueError('Missing embedding or audio identity mismatch')
            vectors.append(np.frombuffer(found[1], dtype='<f4').copy())
    finally:
        db.close()
    embedding = np.stack(vectors)
    if embedding.shape[1] != identity['dimension'] or not np.isfinite(embedding).all():
        raise ValueError('Invalid embeddings')
    va = np.asarray([r['features'] for r in selected], float)
    if va.shape != (len(selected), 2) or not np.isfinite(va).all():
        raise ValueError('Invalid VA')
    train = np.array([r['split'] == 'train' for r in selected])
    mean, sd = embedding[train].mean(0, dtype=np.float64), embedding[train].std(0, ddof=1, dtype=np.float64)
    scale = np.maximum(sd, 1e-6)
    normalized = ((embedding-mean)/scale).astype(np.float32)
    labels = sorted({Counter(r['votes']).most_common(1)[0][0] for r in selected})
    label_for = np.array([Counter(r['votes']).most_common(1)[0][0] for r in selected])
    prototypes, embedding_bounds = {}, {}
    for label in labels:
        mask = train & (label_for == label)
        raw = stats(va[mask], args.k)
        clipped = dict(raw, low=np.clip(raw['low'], 0, 1).tolist(), high=np.clip(raw['high'], 0, 1).tolist())
        prototypes[label] = dict(raw=raw, normalized=clipped, mapping=rank_emojis(clipped, emojis))
        embedding_bounds[label] = stats(normalized[mask], args.k)
    save(args.output/'audio_class_intervals.json', prototypes)
    save(args.output/'embedding_class_intervals.json', embedding_bounds)
    np.savez_compressed(args.output/'normalized_features.npz', embedding=normalized, va=va,
                        embedding_train_mean=mean, embedding_train_sd=sd, embedding_scale=scale,
                        dataset=np.array([r['dataset'] for r in selected]),
                        wav_id=np.array([r['wav_id'] for r in selected]), label=label_for,
                        split=np.array([r['split'] for r in selected]))
    with (args.output/'audio_mappings.jsonl').open('w', encoding='utf-8') as stream:
        for r, label in zip(selected, label_for):
            p = prototypes[label]
            stream.write(json.dumps(dict(dataset=r['dataset'], wav_id=r['wav_id'], split=r['split'],
                majority_label=str(label), votes=max(Counter(r['votes']).values()), raw_va=r['features'],
                interval_reference=str(label), va_interval=p['normalized'],
                embedding_interval_reference=str(label), **p['mapping'],
                interpretation='annotation_conditioned_class_proxy_not_utterance_uncertainty'), ensure_ascii=False)+'\n')
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    summary = dict(k=args.k, survey_audit=audit, n_selected=len(selected),
        counts=dict(Counter(r['dataset'] for r in selected)), split_counts=dict(Counter(r['split'] for r in selected)),
        label_counts=dict(Counter(label_for)), feature_dimension=int(embedding.shape[1]),
        survey_sha256=digest(args.survey), manifest_sha256=digest(manifest), cache_identity=identity,
        normalization=dict(survey='(VA+1)/2, SD/2; nominal [-1,1] to [0,1]',
                           audio_va='identity; frozen encoder nominal [0,1]; no empirical min-max or semantic calibration',
                           embedding='global per-dimension train-only z score, sample SD, floor 1e-6'),
        audio_va_outside_nominal=int(np.any((va < 0) | (va > 1), axis=1).sum()),
        fitting='pooled train-only strict-majority class prototypes across all three years',
        matching='2D rectangle intersection over union; zero overlap and ties abstain; all 20 emojis',
        limitations=['Annotations used for class assignment: not label-free inference or emoji accuracy evaluation.',
                     'All recordings sharing a majority label share a prototype; SD is between recordings, not per-audio uncertainty.',
                     'Embedding coordinates have no survey analogue; embeddings are normalized and stored, not overlapped with VA.',
                     'Equal numerical domains do not establish survey/model calibration.',
                     'No production provider, checkpoint or genuine annotations overwritten.'])
    save(args.output/'manifest.json', summary)
    print(json.dumps(dict(n_selected=len(selected), survey=audit, mappings={k:v['mapping']['emoji_id'] for k,v in prototypes.items()}), ensure_ascii=True))


if __name__ == '__main__':
    main()
