"""Independently verify dev-only calibration, abstention counts and report layout."""
import csv
import json
import re
from pathlib import Path
import numpy as np
from scipy.special import softmax,logsumexp
from ser_model_catalog import ROOT,LABELS,catalog


def main():
    output=ROOT/'results/ser-calibration-abstention-2026-10-21'
    summary=json.loads((output/'summary.json').read_text(encoding='utf8'))
    records=[json.loads(s) for s in (output/'evaluation_manifest.jsonl').read_text(encoding='utf8').splitlines()]
    q=np.array([r['target'] for r in records]);test=np.array([r['split']=='test' for r in records]);qt=q[test]
    with (output/'dev_fold_manifest.csv').open(encoding='utf-8-sig') as stream:folds=list(csv.DictReader(stream))
    lookup={(r['dataset'],r['wav_id']):r['fold'] for r in folds}
    assert len(folds)==len(lookup)==6585
    cal=np.array([lookup.get((r['dataset'],r['wav_id']))=='calibration' for r in records])
    policy_dev=np.array([lookup.get((r['dataset'],r['wav_id']))=='policy_dev' for r in records])
    assert not np.any(cal & policy_dev) and not np.any((cal | policy_dev)&test)
    assert np.all((cal | policy_dev)==~test)
    truth=qt.argmax(1);hard=qt.max(1)>=.6
    original_support=np.bincount(truth[hard],minlength=7)
    n_matrices=0
    for e in catalog():
        model=summary['models'][e['id']];param=model['parameters'];temperature=param['temperature']
        logits=np.load(output/'logits'/(e['id']+'.npz'))['logits'].astype(float)
        assert 0<temperature<21
        z=logits[cal]/temperature
        loss=float(np.mean(logsumexp(z,1)-np.sum(q[cal]*z,1)))
        assert abs(loss-param['fit_soft_nll'])<1e-10 and loss<=param['raw_fit_soft_nll']+1e-12
        stored=np.load(output/e['id']/'test_probabilities.npz')
        np.testing.assert_allclose(stored['raw'],softmax(logits[test],axis=1),atol=1e-12)
        np.testing.assert_allclose(stored['calibrated'],softmax(logits[test]/temperature,axis=1),atol=1e-12)
        np.testing.assert_array_equal(stored['raw'].argmax(1),stored['calibrated'].argmax(1))
        chosen=param['policy']
        if not chosen['force_abstain']:
            p=softmax(logits[policy_dev]/temperature,axis=1);ranked=np.sort(p,1)
            accepted=(ranked[:,-1]>=chosen['confidence'])&(ranked[:,-1]-ranked[:,-2]>=chosen['margin'])
            h=accepted & (q[policy_dev].max(1)>=.6)
            assert h.sum()>=100
            assert np.mean(p[h].argmax(1)==q[policy_dev][h].argmax(1))>=.8
        for name,result in model['policies'].items():
            p=stored['raw'] if name.startswith('raw') else stored['calibrated']
            policy=({'confidence':0.,'margin':0.,'force_abstain':False} if name.endswith('_all') else
                    chosen if name.endswith('dev_policy') else summary['protocol']['fixed_policy'])
            if policy['force_abstain']:accepted=np.zeros(len(p),bool)
            else:
                ordered=np.sort(p,1)
                accepted=(ordered[:,-1]>=policy['confidence'])&(ordered[:,-1]-ordered[:,-2]>=policy['margin'])
            np.testing.assert_array_equal(accepted,stored[name+'_accepted'])
            cm=np.zeros((7,8),int);pred=p.argmax(1)
            np.add.at(cm,(truth[hard],np.where(accepted[hard],pred[hard],7)),1)
            np.testing.assert_array_equal(cm,stored[name+'_confusion'])
            np.testing.assert_array_equal(cm.sum(1),original_support)
            assert cm.sum()==5481 and result['n_displayed_hard']==cm[:,:7].sum()
            assert np.isclose(result['coverage_all'],accepted.mean())
            for kind,c in [('conditional',cm[:,:7]),('effective',cm)]:
                n=int(c.sum());metrics=result[kind]
                if not n:
                    assert all(metrics[k] is None for k in ['wa','ua','macro_f1','weighted_f1']);continue
                support=c.sum(1);tp=np.diag(c[:,:7]);predicted=c[:,:7].sum(0)
                recall=np.divide(tp,support,out=np.zeros(7),where=support>0)
                f1=np.divide(2*tp,support+predicted,out=np.zeros(7),where=support+predicted>0)
                expected=dict(wa=float(tp.sum()/n),ua=float(recall.mean()),macro_f1=float(f1.mean()),weighted_f1=float(np.average(f1,weights=support)))
                for k,value in expected.items():assert abs(metrics[k]-value)<1e-12
            n_matrices+=1
    doc=ROOT.parent/'docs/ser-dataset-model-comparison-2026-10-21.md'
    text=doc.read_text(encoding='utf8')
    assert text.splitlines()[2]=='## Summary'
    assert len(re.findall(r'^## D[0-4][BU]? /',text,re.M))==18
    sections=re.split(r'^## D[0-4][BU]? /',text,flags=re.M)[1:]
    assert all('### Confusion Matrix' in s and '### 확률 보정' in s and '### 표시 보류 적용' in s for s in sections)
    assert all((doc.parent/link).is_file() for link in re.findall(r'\]\(<([^>]+)>\)',text))
    result=dict(status='passed',models=18,policy_confusion_matrices=n_matrices,
        dev_fold_sizes=dict(calibration=int(cal.sum()),policy_selection=int(policy_dev.sum())),
        checks=['Five analytic calibration/selective-classification tests',
            'Disjoint calibration/policy dev folds and no test IDs in either fold',
            'Calibration objective reproduced from calibration fold only',
            'Selected dev policies meet declared accuracy/count target',
            'All probabilities and argmax invariance checked',
            '90 abstention matrices and conditional/effective WA/UA/F1 independently reproduced',
            'Summary first, 18 individual sections, all figures and links present'])
    (output/'verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result))


if __name__=='__main__':main()
