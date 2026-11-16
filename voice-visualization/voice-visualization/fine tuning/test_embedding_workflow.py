"""Leakage, cache identity and gradient checks for the frozen embedding path."""
import json
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest
import numpy as np
import torch
from extract_frozen_embeddings import connect_cache, pilot_rows, DIM, digest, REVISION
from train_embedding_soft_labels import read_cache, standardize, make_head
from train_va_soft_labels import soft_ce, LABELS, distribution_metrics, hard_metrics


class EmbeddingTests(unittest.TestCase):
    def test_normalization_uses_training_only(self):
        x=np.array([[0,2],[2,2],[10000,-999]],dtype=np.float32)
        normalized,mean,scale=standardize(x,np.array([True,True,False]))
        np.testing.assert_allclose(mean,[1,2])
        self.assertAlmostEqual(scale[0],1.)
        self.assertAlmostEqual(float(normalized[:2,0].mean()),0.)
        self.assertTrue(np.isfinite(normalized).all())

    def test_pilot_cannot_draw_dev_or_test(self):
        rows=[dict(dataset='year',audio_sha256=str(i),split=split) for i,split in
              enumerate(['train']*8+['dev']*8+['test']*8)]
        self.assertEqual(len(pilot_rows(rows)),5)
        self.assertTrue(all(r['split']=='train' for r in pilot_rows(rows)))

    def test_cache_requires_exact_audio_split_and_full_coverage(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); manifest=root/'split.jsonl'
            rows=[dict(dataset='year',wav_id=str(i),audio_sha256=str(i),split='train') for i in range(2)]
            manifest.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
            identity=dict(split_manifest_sha256=digest(manifest),revision=REVISION,dimension=DIM)
            db=connect_cache(root,identity)
            db.execute('INSERT INTO embeddings VALUES (?,?,?,?,?,?,?)',
                       ('year','0','0',np.ones(DIM,dtype='<f4').tobytes(),1.,1.,0.))
            db.commit(); db.close()
            with self.assertRaises(ValueError): read_cache(root/'embeddings.sqlite',manifest)
            matched,vectors,_=read_cache(root/'embeddings.sqlite',manifest,allow_partial=True)
            self.assertEqual(vectors.shape,(1,DIM))
            with self.assertRaises(ValueError): connect_cache(root,{**identity,'revision':'wrong'})
            rows[0]['audio_sha256']='wrong'
            manifest.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
            with self.assertRaises(ValueError): read_cache(root/'embeddings.sqlite',manifest,allow_partial=True)

    def test_both_head_shapes_backpropagate_soft_targets(self):
        for width in [DIM,DIM+2]:
            for kind in ['linear','mlp64']:
                head=make_head(kind,width)
                logits=head(torch.randn(4,width))
                q=torch.zeros(4,7); q[:,0]=.6; q[:,4]=.4
                loss=soft_ce(logits,q); loss.backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters()))
                self.assertEqual(logits.shape,(4,7))

    def test_full_comparison_runs_on_synthetic_fixture(self):
        # Integration plumbing only: these invented vectors/labels are never human evidence.
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); baseline=root/'baseline'; baseline.mkdir()
            rng=np.random.default_rng(1); rows=[]; targets=[]
            for split,n in [('train',21),('dev',7),('test',7)]:
                for i in range(n):
                    label=i%7; q=[0.]*7; q[label]=.8; q[(label+1)%7]=.2
                    rows.append(dict(dataset='synthetic',wav_id=str(len(rows)),audio_sha256=str(len(rows)),
                        split=split,target=q,features=[label/7,.4],majority_label=LABELS[label],
                        top_votes=4,annotation_group='synthetic'))
            manifest=baseline/'split_manifest.jsonl'
            manifest.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
            (baseline/'protocol.json').write_text(json.dumps(dict(labels=LABELS,counts=dict(train=21,dev=7,test=7))))
            import csv
            with (baseline/'test_predictions.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=['dataset','wav_id',*['target_'+k for k in LABELS]])
                writer.writeheader()
                for r in rows[-7:]:
                    writer.writerow(dict(dataset='synthetic',wav_id=r['wav_id'],**dict(zip(['target_'+k for k in LABELS],r['target']))))
            prior=np.ones((7,7))/7; q=np.array([r['target'] for r in rows[-7:]])
            hard,_=hard_metrics(rows[-7:],prior)
            metrics=dict(distribution=distribution_metrics(q,prior),strict_majority=hard)
            (baseline/'summary.json').write_text(json.dumps(dict(test=dict(train_prior=metrics,selected=metrics))))
            cache=root/'cache'; identity=dict(split_manifest_sha256=digest(manifest),revision=REVISION,dimension=DIM)
            db=connect_cache(cache,identity)
            for r in rows:
                v=rng.normal(0,.01,DIM).astype('<f4'); v[LABELS.index(r['majority_label'])]+=2
                db.execute('INSERT INTO embeddings VALUES (?,?,?,?,?,?,?)',
                           ('synthetic',r['wav_id'],r['audio_sha256'],v.tobytes(),1.,1.,0.))
            db.commit(); db.close()
            output=root/'out'
            subprocess.run([sys.executable,str(Path(__file__).with_name('train_embedding_soft_labels.py')),
                '--baseline',str(baseline),'--cache',str(cache/'embeddings.sqlite'),
                '--output',str(output),'--device','cpu'],check=True,capture_output=True,text=True)
            summary=json.loads((output/'summary.json').read_text())
            self.assertEqual(summary['n_records'],35)
            self.assertEqual(set(summary['test']),{'embedding','embedding_va'})
            self.assertTrue(all(v['checkpoint_predictions_match'] for v in summary['verification'].values()))


if __name__=='__main__': unittest.main()
