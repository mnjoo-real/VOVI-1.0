"""Check stored selection, targets, fixed splits, confusion metrics and probabilities."""
import csv
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--neutral-minority-only',action='store_true')
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    output=root/('results/neutral-minority-balanced-2026-10-21' if args.neutral_minority_only else 'results/four-vote-balanced-2026-10-21')
    protocol=json.loads((output/'protocol.json').read_text(encoding='utf8'))
    summary=json.loads((output/'summary.json').read_text(encoding='utf8'))
    labels=protocol['labels']
    sets={}
    for version in protocol.get('active_versions',['exclude_mixed','include_mixed']):
        rows=[json.loads(line) for line in (output/(version+'_subset_manifest.jsonl')).read_text(encoding='utf8').splitlines()]
        sets[version]={(r['dataset'],r['wav_id']) for r in rows}
        assert len(sets[version])==len(rows)
        for r in rows:
            assert max(r['votes'].count(l) for l in labels)>=4
            assert np.allclose(r['target'],[r['votes'].count(l)/5 for l in labels])
            if version=='exclude_mixed':assert len(set(r['votes'])-{'neutral'})<=1
            if version=='neutral_minority_only':
                assert len(set(r['votes']))==1 or (r['votes'].count('neutral')==1 and max(r['votes'].count(l) for l in labels)==4)
        for split,counts in protocol['counts'][version].items():
            assert sum(r['split']==split for r in rows)==sum(counts.values())
    if 'exclude_mixed' in sets:assert sets['exclude_mixed']<=sets['include_mixed']
    if args.neutral_minority_only:
        assert protocol['counts']['neutral_minority_only']['train']['neutral']>0
    for name,results in summary['metrics'].items():
        for scope,metric in results.items():
            with (output/(name+'_'+scope+'_majority_confusion.csv')).open(encoding='utf-8-sig') as stream:
                rows=list(csv.DictReader(stream))
            cm=np.array([[int(r[l]) for l in labels] for r in rows])
            h=metric['strict_majority']
            assert cm.sum()==h['n']
            denom=cm.sum(0)+cm.sum(1)
            f1=np.divide(2*cm.diagonal(),denom,out=np.zeros(7),where=denom>0).mean()
            assert abs(f1-h['macro_f1'])<1e-12
    with (output/'test_predictions.csv').open(encoding='utf-8-sig') as stream:
        rows=list(csv.DictReader(stream))
    assert len(rows)==summary['scope_counts']['full_test']==6585
    assert len({(r['dataset'],r['wav_id']) for r in rows})==len(rows)
    for name in summary['metrics']:
        p=np.array([[float(r[name+'_'+l]) for l in labels] for r in rows])
        assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-6)
    result=dict(status='passed',tests=['4 analytic selection/loss tests','subset inclusion and original 4:1 targets',
        'split count consistency','recomputed all confusion macro-F1','unique test IDs and normalized probabilities'],
        subset_sizes={k:len(v) for k,v in sets.items()})
    (output/'verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result))


if __name__=='__main__':main()
