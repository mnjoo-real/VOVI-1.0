"""Independent artifact checks after completing the 18-model comparison."""
import csv
import hashlib
import json
from pathlib import Path
import re
import numpy as np


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))


def main():
    root=Path(__file__).resolve().parent
    output=root/'results/remaining-feature-modes-2026-10-21'
    comparison=root/'results/ser-comparison-2026-10-21'
    summary=json.loads((output/'summary.json').read_text(encoding='utf8'))
    assert summary['n_new_models']==10
    labels=['happiness','angry','disgust','fear','neutral','sadness','surprise']
    manifest=[json.loads(s) for s in (root/'results/embedding-7emotion-2026-10-15/baseline_split_manifest.jsonl').read_text(encoding='utf8').splitlines()]
    expected={(r['dataset'],r['wav_id']):r['target'] for r in manifest if r['split']=='test'}
    for name,verification in summary['verification'].items():
        directory=output/name
        assert hashlib.sha256((directory/'head.pt').read_bytes()).hexdigest()==verification['checkpoint_sha256']
        saved=read(directory/'test_predictions.csv')
        assert len(saved)==len(expected)==6585
        assert {(r['dataset'],r['wav_id']) for r in saved}==set(expected)
        for r in saved:
            np.testing.assert_allclose([float(r['target_'+l]) for l in labels],expected[r['dataset'],r['wav_id']],atol=1e-7)
        probs=np.array([[float(r['pred_'+l]) for l in labels] for r in saved])
        assert np.isfinite(probs).all() and (probs>=0).all() and np.allclose(probs.sum(1),1,atol=1e-6)
        curves=read(directory/'learning_curves.csv')
        selected=summary['selection'][name]
        best=min(float(r['dev_balanced_soft_ce']) for r in curves)
        assert abs(best-selected['dev_balanced_soft_ce'])<1e-12
    coverage=read(comparison/'experiment_coverage.csv')
    assert len(coverage)==18 and all(r['status']=='evaluated' for r in coverage)
    metric_rows=read(comparison/'metrics.csv')
    cells=read(comparison/'confusion_matrices.csv')
    assert len(metric_rows)==144 and len(cells)==144*49
    groups={}
    for c in cells:groups.setdefault((c['dataset'],c['mode'],c['scope']),[]).append(c)
    for r in metric_rows:
        cs=groups[r['dataset'],r['mode'],r['scope']]
        cm=np.array([[int(next(c['count'] for c in cs if c['true_label']==a and c['predicted_label']==b)) for b in labels] for a in labels])
        support=cm.sum(1);tp=cm.diagonal();f1=2*tp/(support+cm.sum(0))
        assert cm.sum()==int(r['n'])
        for key,value in [('weighted_accuracy',tp.sum()/cm.sum()),('unweighted_accuracy',(tp/support).mean()),
                          ('macro_f1',f1.mean()),('weighted_f1',np.average(f1,weights=support))]:
            assert abs(float(r[key])-value)<1e-12
    doc=root.parent/'docs/ser-dataset-model-comparison-2026-10-21.md'
    contents=doc.read_text(encoding='utf8')
    assert (contents.count('### D')==18 or len(re.findall(r'^## D[0-4][BU]? /',contents,re.M))==18) and '| 미학습 |' not in contents
    assert all((doc.parent/link).is_file() for link in re.findall(r'\]\(<([^>]+)>\)',contents))
    result=dict(status='passed',new_models=10,total_models=18,n_metric_rows=144,n_confusion_matrices=144,
        checks=['New checkpoint hashes and original fixed test targets','Normalized probabilities on 6585 unique test IDs',
                'Each selected epoch achieves minimum dev loss','No missing modality cells',
                'All WA/UA/F1 independently recomputed from confusion matrices','All document artifact links exist'])
    (output/'verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result))


if __name__=='__main__':main()
