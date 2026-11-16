"""Head-only dev/test inference; verify against every stored test prediction."""
import csv
import json
import sqlite3
import numpy as np
import torch
from ser_model_catalog import ROOT,LABELS,catalog
from extract_frozen_embeddings import read_manifest,digest,REVISION
from train_va_soft_labels import save


def main():
    output=ROOT/'results/ser-calibration-abstention-2026-10-21'
    output.mkdir(exist_ok=False);(output/'logits').mkdir()
    base=ROOT/'results/embedding-7emotion-2026-10-15'
    manifest=base/'baseline_split_manifest.jsonl'
    rows=[r for r in read_manifest(manifest) if r['split'] in ['dev','test']]
    indices={(r['dataset'],r['wav_id']):i for i,r in enumerate(rows)}
    embedding=np.empty((len(rows),1024),np.float32);seen=set()
    print('Reading dev/test frozen embeddings with one streaming SQLite query.',flush=True)
    with sqlite3.connect(f'{(base/"cache/embeddings.sqlite").resolve().as_uri()}?mode=ro',uri=True) as db:
        identity=json.loads(db.execute("SELECT value FROM identity WHERE key='identity'").fetchone()[0])
        assert identity['split_manifest_sha256']==digest(manifest) and identity['revision']==REVISION and identity['dimension']==1024
        for year,wav,sha,vector in db.execute('SELECT dataset,wav_id,audio_sha256,vector FROM embeddings'):
            key=year,wav
            if key not in indices:continue
            i=indices[key];assert rows[i]['audio_sha256']==sha and key not in seen
            v=np.frombuffer(vector,dtype='<f4');assert v.shape==(1024,) and np.isfinite(v).all()
            embedding[i]=v;seen.add(key)
    assert len(seen)==len(rows)==13170
    va=np.array([r['features'] for r in rows],np.float32)
    test=np.array([r['split']=='test' for r in rows])
    test_rows=[r for r,k in zip(rows,test) if k]
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    (output/'evaluation_manifest.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf8')
    verified={}
    for entry in catalog():
        ck=torch.load(entry['checkpoint'],map_location='cpu',weights_only=True)
        assert list(ck['labels'])==LABELS
        if 'split_manifest_sha256' in ck:assert ck['split_manifest_sha256']==digest(manifest)
        mode=entry['mode']
        features=va if mode=='VA-only' else (embedding if mode=='Embedding' else np.concatenate([embedding,va],1))
        if 'mean' in ck:
            mean=ck['mean'].numpy();scale=ck['scale'].numpy()
        else:
            protocol=json.loads((ROOT/'results/soft-label-va-2026-10-15/protocol.json').read_text(encoding='utf8'))
            mean=np.array(protocol['standardization']['mean'],np.float32);scale=np.array(protocol['standardization']['scale'],np.float32)
        assert mean.shape==scale.shape==(features.shape[1],) and np.all(scale>0)
        hidden=16 if mode=='VA-only' else 64
        head=torch.nn.Sequential(torch.nn.Linear(features.shape[1],hidden),torch.nn.Tanh(),torch.nn.Linear(hidden,7))
        head.load_state_dict(ck['state_dict'],strict=True);head.eval()
        with torch.no_grad():
            logits=head(torch.tensor((features-mean)/scale)).numpy()
            p=torch.softmax(torch.tensor(logits[test]),1).numpy()
        with entry['predictions'].open(encoding='utf-8-sig',newline='') as stream:
            saved={(r['dataset'],r['wav_id']):r for r in csv.DictReader(stream)}
        expected=np.array([[float(saved[(r['dataset'],r['wav_id'])][entry['prefix']+l]) for l in LABELS] for r in test_rows])
        np.testing.assert_allclose(p,expected,atol=1e-6,rtol=1e-5)
        assert np.isfinite(logits).all()
        np.savez_compressed(output/'logits'/(entry['id']+'.npz'),logits=logits)
        verified[entry['id']]=dict(checkpoint_sha256=digest(entry['checkpoint']),saved_test_predictions_match=True,
                                 max_absolute_probability_difference=float(np.max(np.abs(p-expected))))
        print('Verified '+entry['id'],flush=True)
    save(output/'logit_verification.json',dict(status='passed',models=verified,manifest_sha256=digest(manifest),
         n_dev=int((~test).sum()),n_test=int(test.sum()),encoder_inference=False,head_retraining=False))


if __name__=='__main__':main()
