"""Verify saved training artifacts without fitting, selecting or retuning a model."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from train_va_soft_labels import LABELS, ROOT, make_head, save


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'results/soft-label-va-2026-10-15')
    args=parser.parse_args(); run=args.run
    protocol=json.loads((run/'protocol.json').read_text(encoding='utf-8'))
    result=json.loads((run/'summary.json').read_text(encoding='utf-8'))
    selection=json.loads((run/'selection_before_test.json').read_text(encoding='utf-8'))
    manifest=[json.loads(line) for line in (run/'split_manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    lookup={(r['dataset'],r['wav_id']):r for r in manifest}
    assert len(lookup)==len(manifest)
    assert len({r['audio_sha256'] for r in manifest})==len(manifest)
    for source in protocol['sources']:
        path=Path(source['path'])
        assert hashlib.sha256(path.read_bytes()).hexdigest()==source['sha256']
        for line in path.read_text(encoding='utf-8').splitlines():
            r=json.loads(line)
            if r['prediction']['status']!='ok':
                continue
            stored=lookup[(source['dataset'],r['wav_id'])]
            assert stored['votes']==r['votes'] and stored['intensities']==r['intensities']
            assert stored['audio_sha256']==r['prediction']['audio_sha256']
            assert stored['features']==[r['prediction'][k] for k in ['valence','arousal']]
            assert stored['target']==[r['vote_counts'][k]/5 for k in LABELS]
    train=[r for r in manifest if r['split']=='train']
    features=np.array([r['features'] for r in train],dtype=np.float32)
    assert np.allclose(features.mean(0),protocol['standardization']['mean'],rtol=1e-6)
    assert np.allclose(features.std(0),protocol['standardization']['scale'],rtol=1e-6)
    assert selection['selected']==result['selected_model']
    assert selection['selected']==min(selection['candidates'],key=lambda c:c['dev_ce'])['model']
    with (run/'test_predictions.csv').open(encoding='utf-8-sig',newline='') as stream:
        predictions=list(csv.DictReader(stream))
    test=[lookup[(r['dataset'],r['wav_id'])] for r in predictions]
    assert len(test)==protocol['counts']['test']
    assert len({(r['dataset'],r['wav_id']) for r in predictions})==len(test)
    assert all(r['split']=='test' for r in test)
    x=np.array([r['features'] for r in test],dtype=np.float32)
    mean=np.array(protocol['standardization']['mean'],dtype=np.float32)
    scale=np.array(protocol['standardization']['scale'],dtype=np.float32)
    name=result['selected_model']
    if name=='train_prior':
        p=np.tile(protocol['train_prior'],(len(test),1))
    else:
        checkpoint=torch.load(run/(name+'.pt'),map_location='cpu',weights_only=True)
        assert checkpoint['labels']==LABELS and checkpoint['feature_order']==['valence','arousal']
        model=make_head(name); model.load_state_dict(checkpoint['state_dict'],strict=True); model.eval()
        torch.set_num_threads(4)
        with torch.no_grad():
            p=torch.softmax(model(torch.tensor((x-mean)/scale)),dim=1).numpy()
    exported=np.array([[float(r['pred_'+label]) for label in LABELS] for r in predictions])
    assert np.allclose(p,exported,atol=1e-6)
    assert np.allclose(exported.sum(1),1,atol=1e-6)
    q=np.array([r['target'] for r in test])
    ce=float(-(q*np.log(exported.clip(1e-12,1))).sum(1).mean())
    assert abs(ce-result['test']['selected']['distribution']['soft_cross_entropy'])<1e-6
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in run.iterdir()
            if p.is_file() and p.suffix in ('.pt','.jsonl','.csv')}
    report=dict(status='passed',n_recordings=len(manifest),n_test=len(test),
        source_targets_and_intensities_preserved=True,audio_hash_overlap=0,
        train_only_standardization_verified=True,dev_only_selection_verified=True,
        saved_checkpoint_reproduces_exported_predictions=True,soft_ce_recomputed=ce,
        artifacts_sha256=hashes,
        evidence='Artifact integrity and numerical reproducibility only; not new generalization or human validation.')
    save(run/'verification.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='artifacts_sha256'},indent=2))


if __name__=='__main__':
    main()
