"""Compare frozen embedding-only / embedding+VA heads using the fixed 1A split."""
import argparse
from contextlib import closing
import csv
import json
import os
from pathlib import Path
import sqlite3
import time

import numpy as np
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from extract_frozen_embeddings import DIM, REVISION, digest, read_manifest, save
from train_va_soft_labels import LABELS, SEED, ROOT, soft_ce, distribution_metrics, evaluate, write_csv


def read_cache(cache, manifest, allow_partial=False):
    with closing(sqlite3.connect(f'{Path(cache).resolve().as_uri()}?mode=ro',uri=True)) as db:
        identity=json.loads(db.execute("SELECT value FROM identity WHERE key='identity'").fetchone()[0])
        if identity['split_manifest_sha256']!=digest(manifest) or identity['revision']!=REVISION or identity['dimension']!=DIM:
            raise ValueError('Cache/model/fixed split identity mismatch')
        rows=read_manifest(manifest); vectors=[]; matched=[]
        for r in rows:
            found=db.execute('SELECT audio_sha256,vector FROM embeddings WHERE dataset=? AND wav_id=?',
                             (r['dataset'],r['wav_id'])).fetchone()
            if found is None:
                if allow_partial: continue
                raise ValueError(f'Incomplete embedding cache: {r["dataset"]}/{r["wav_id"]}')
            if found[0]!=r['audio_sha256']:
                raise ValueError('Embedding audio identity mismatch')
            v=np.frombuffer(found[1],dtype='<f4').copy()
            if v.shape!=(DIM,) or not np.isfinite(v).all():
                raise ValueError('Invalid cached vector')
            matched.append(r); vectors.append(v)
    if not vectors: raise ValueError('No cached embeddings')
    return matched,np.stack(vectors),identity


def standardize(features, train):
    mean=features[train].mean(axis=0,dtype=np.float64).astype(np.float32)
    scale=features[train].std(axis=0,dtype=np.float64).astype(np.float32)
    scale=np.maximum(scale,1e-6)
    return ((features-mean)/scale).astype(np.float32),mean,scale


def make_head(kind,width):
    if kind=='linear': return torch.nn.Linear(width,7)
    if kind=='mlp64': return torch.nn.Sequential(torch.nn.Linear(width,64),torch.nn.Tanh(),torch.nn.Linear(64,7))
    raise ValueError(kind)


def fit(kind,x,q,train,dev,device,epochs=150):
    torch.manual_seed(SEED)
    model=make_head(kind,x.shape[1]).to(device)
    lr=.003 if kind=='linear' else .0015
    optimizer=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=.0001)
    xt=torch.tensor(x[train],device=device); qt=torch.tensor(q[train],device=device)
    xd=torch.tensor(x[dev],device=device); qd=torch.tensor(q[dev],device=device)
    best=float('inf'); best_epoch=0; state=None; curve=[]
    for epoch in range(1,epochs+1):
        model.train(); optimizer.zero_grad()
        loss=soft_ce(model(xt),qt); loss.backward(); optimizer.step()
        model.eval()
        with torch.no_grad(): dev_ce=float(soft_ce(model(xd),qd))
        if not np.isfinite(dev_ce): raise ValueError('Nonfinite loss')
        curve.append(dict(epoch=epoch,train_ce_before_step=float(loss.detach()),dev_ce=dev_ce))
        if dev_ce<best:
            best,best_epoch=dev_ce,epoch
            state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch%25==0: print(f'{kind} epoch={epoch} dev_CE={dev_ce:.6f}',flush=True)
        if epoch-best_epoch>=20: break
    model.load_state_dict(state); model.eval()
    return model,dict(kind=kind,best_epoch=best_epoch,epochs_run=len(curve),dev_ce=best,
        learning_rate=lr,weight_decay=.0001),curve


def verify_baseline(manifest_rows,baseline):
    saved=json.loads((baseline/'protocol.json').read_text(encoding='utf-8'))
    counts={k:sum(r['split']==k for r in manifest_rows) for k in ['train','dev','test']}
    if counts!=saved['counts'] or saved['labels']!=LABELS:
        raise ValueError('1A counts/labels mismatch')
    bykey={(r['dataset'],r['wav_id']):r for r in manifest_rows if r['split']=='test'}
    with (baseline/'test_predictions.csv').open(encoding='utf-8-sig',newline='') as stream:
        predictions=list(csv.DictReader(stream))
    if len(predictions)!=len(bykey): raise ValueError('Baseline test coverage mismatch')
    for row in predictions:
        r=bykey.pop((row['dataset'],row['wav_id']))
        if not np.allclose([float(row['target_'+k]) for k in LABELS],r['target']):
            raise ValueError('Baseline target mismatch')
    if bykey: raise ValueError('Baseline test IDs mismatch')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if (args.output/'summary.json').exists():
        raise FileExistsError('Completed experiment exists; no automatic test rerun')
    if args.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA explicitly required')
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    np.random.seed(SEED); torch.manual_seed(SEED)
    manifest=args.baseline/'split_manifest.jsonl'
    records,embedding,identity=read_cache(args.cache,manifest,allow_partial=args.smoke)
    q=np.array([r['target'] for r in records],dtype=np.float32)
    if args.smoke:
        # Smoke uses original TRAIN recordings only; no change to the actual split.
        keep=np.array([r['split']=='train' for r in records])
        records=[r for r,k in zip(records,keep) if k]; embedding=embedding[keep]; q=q[keep]
        if len(records)<5: raise ValueError('Need at least 5 original train embeddings for smoke')
        n_train=max(2,int(len(records)*.8))
        train=np.arange(len(records))<n_train; dev=~train
        normalized,mean,scale=standardize(embedding,train)
        model,info,_=fit('linear',normalized,q,train,dev,args.device,epochs=3)
        with torch.no_grad(): p=torch.softmax(model(torch.tensor(normalized,device=args.device)),1).cpu().numpy()
        assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
        torch.save(dict(state_dict={k:v.cpu() for k,v in model.state_dict().items()},
                        smoke_only=True),args.output/'smoke_head.pt')
        save(args.output/'smoke.json',dict(status='passed',original_train_recordings=len(records),
             head_gradient_steps=3,probabilities_valid=True,
             evidence='Real cached embeddings and training path smoke only; no test evaluation or model accuracy claim.'))
        print('Real train-only embedding/head smoke passed.',flush=True)
        return
    verify_baseline(records,args.baseline)
    split=np.array([r['split'] for r in records]); train=split=='train'; dev=split=='dev'; test=split=='test'
    va=np.array([r['features'] for r in records],dtype=np.float32)
    protocol=dict(seed=SEED,labels=LABELS,embedding_identity=identity,
        baseline_split_sha256=digest(manifest),baseline_protocol_sha256=digest(args.baseline/'protocol.json'),
        baseline_summary_sha256=digest(args.baseline/'summary.json'),
        fixed_candidates=['embedding_linear','embedding_mlp64','embedding_va_linear','embedding_va_mlp64'],
        selection='Per feature mode, choose lowest dev soft CE before any test evaluation. No test retuning.',
        max_epochs=150,patience=20,full_batch=True,device=args.device,torch=torch.__version__,
        encoder_fine_tuned=False,feature_normalization='train-only mean/std per dimension; std floor=1e-6',
        speaker_independent=False,external_validation=False)
    save(args.output/'protocol.json',protocol)
    before=time.perf_counter(); modes={}; curves=[]; candidates=[]
    for mode,features in [('embedding',embedding),('embedding_va',np.concatenate([embedding,va],axis=1))]:
        normalized,mean,scale=standardize(features,train)
        models=[]
        for kind in ['linear','mlp64']:
            name=mode+'_'+kind
            print('Training '+name,flush=True)
            model,info,curve=fit(kind,normalized,q,train,dev,args.device)
            info.update(model=name,feature_mode=mode)
            checkpoint=dict(model_name=name,kind=kind,width=features.shape[1],feature_mode=mode,
                state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                mean=torch.tensor(mean),scale=torch.tensor(scale),labels=LABELS,
                split_manifest_sha256=protocol['baseline_split_sha256'],embedding_revision=REVISION,
                best_epoch=info['best_epoch'])
            torch.save(checkpoint,args.output/(name+'.pt'))
            candidates.append(info); curves.extend(dict(model=name,**row) for row in curve)
            models.append((model,info))
        model,chosen=min(models,key=lambda pair:pair[1]['dev_ce'])
        # Keep only each mode's dev winner; other heads are never tested.
        modes[mode]=(model,chosen,normalized[test])
    selection={k:v[1] for k,v in modes.items()}
    save(args.output/'selection_before_test.json',dict(winners=selection,candidates=candidates))
    write_csv(args.output/'learning_curves.csv',curves)
    test_records=[r for r,m in zip(records,test) if m]; metrics={}; strata=[]; verification={}
    for mode,(model,chosen,features) in modes.items():
        with torch.no_grad(): p=torch.softmax(model(torch.tensor(features,device=args.device)),1).cpu().numpy()
        metric,groups=evaluate(test_records,q[test],p,mode,args.output)
        metrics[mode]=metric; strata.extend(groups)
        rows=[]
        for r,probs in zip(test_records,p):
            rows.append(dict(dataset=r['dataset'],wav_id=r['wav_id'],majority_label=r['majority_label'],top_votes=r['top_votes'],
                prediction=LABELS[int(probs.argmax())],
                **{'target_'+k:v for k,v in zip(LABELS,r['target'])},
                **{'pred_'+k:float(v) for k,v in zip(LABELS,probs)}))
        write_csv(args.output/(mode+'_test_predictions.csv'),rows)
        # Re-load exact saved checkpoint and compare the same saved predictions.
        ck=torch.load(args.output/(chosen['model']+'.pt'),map_location='cpu',weights_only=True)
        restored=make_head(ck['kind'],ck['width']).to(args.device)
        restored.load_state_dict(ck['state_dict']); restored.eval()
        with torch.no_grad(): reloaded=torch.softmax(restored(torch.tensor(features,device=args.device)),1).cpu().numpy()
        if not np.allclose(p,reloaded,atol=1e-6): raise ValueError('Saved head prediction mismatch')
        verification[mode]=dict(checkpoint_predictions_match=True,predicted_labels=sorted(set(row['prediction'] for row in rows)))
    write_csv(args.output/'test_stratified_metrics.csv',strata)
    old=json.loads((args.baseline/'summary.json').read_text(encoding='utf-8'))
    result=dict(stage='full_embedding_comparison',n_records=len(records),n_test=len(test_records),
        selected_by_dev=selection,test=metrics,
        prior_baseline_test=old['test']['train_prior'],va_baseline_test=old['test']['selected'],
        verification=verification,elapsed_head_training_seconds=time.perf_counter()-before,
        encoder_fine_tuned=False,emoji_training=False,
        limitations=['Exploratory internal holdout; no speaker IDs or speaker-independent claim.',
                     'Test already inspected for VA baseline; no fully unseen external validation.',
                     'Four fixed candidates, no test-driven hyperparameter updates.',
                     'Embedding encodes phonetic/speaker/content information as well as emotion; gains do not isolate their cause.'])
    save(args.output/'summary.json',result)
    lines=['# 1B: frozen embedding 7감정 비교','',
        '기존 1A와 같은 음성·분할·5표 정답을 사용했다. encoder는 고정하고 head만 학습했다.',
        'embedding은 전체 발화의 마지막 hidden state를 시간 평균한 1,024차원이다. embedding+VA는 1,026차원이다.', '',
        '## Test 결과','',
        '| 모델 | soft CE ↓ | Brier ↓ | majority macro-F1 ↑ | majority UAR ↑ |','|---|---:|---:|---:|---:|']
    for name,m in [('prior',old['test']['train_prior']),('VA-only',old['test']['selected']),*metrics.items()]:
        d,h=m['distribution'],m['strict_majority']
        lines.append(f"| {name} | {d['soft_cross_entropy']:.4f} | {d['brier_sum_classes']:.4f} | {h['macro_f1']:.4f} | {h['uar_present_classes']:.4f} |")
    lines+=['', 'soft 지표는 전체 test, hard 지표는 3표 이상 엄격 다수결 집단이다. 표준화는 train만 사용하고 feature mode별 head를 dev CE로 선택한 후 test를 평가했다. 각 mode에서 탈락한 head는 test에서 비교하지 않았다.', '',
        '연차·합의도·조합별 결과는 test_stratified_metrics.csv, label별 결과는 *_majority_confusion.csv에 있다. checkpoint와 예측·정답·분할 SHA를 보존했다.', '',
        '화자/세션 ID가 없고 전체 자료와 VA 기준 test를 이미 탐색했으므로 외부 검증 또는 화자 독립 정확도로 해석하지 않는다. embedding 향상은 음성 내용·화자 특성도 반영할 수 있다. emoji 적합도와 VA 회귀 정확도는 평가하지 않았다.', '']
    (args.output/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=True,indent=2),flush=True)


if __name__=='__main__':
    main()
