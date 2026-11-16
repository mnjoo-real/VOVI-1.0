"""Frozen embedding heads: unanimous-only training, equal class contribution."""
from collections import Counter
import json
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from train_embedding_soft_labels import read_cache, standardize, make_head
from train_va_soft_labels import ROOT, LABELS, SEED, evaluate, write_csv, save
from extract_frozen_embeddings import digest, REVISION


def equal_class_weights(y):
    counts = np.bincount(y, minlength=7)
    if np.any(counts == 0):
        raise ValueError('Every class must be present')
    return len(y)/(7*counts.astype(float))


def main():
    output=ROOT/'results/unanimous-balanced-2026-10-21'
    output.mkdir(exist_ok=False)
    base=ROOT/'results/embedding-7emotion-2026-10-15'
    manifest=base/'baseline_split_manifest.jsonl'
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    np.random.seed(SEED)
    records, embedding, identity=read_cache(base/'cache/embeddings.sqlite', manifest)
    q=np.array([r['target'] for r in records],np.float32)
    unanimous=q.max(1)==1
    splits=np.array([r['split'] for r in records])
    train=unanimous & (splits=='train')
    dev=unanimous & (splits=='dev')
    test=splits=='test'
    y=q.argmax(1)
    train_weights=equal_class_weights(y[train])
    dev_weights=equal_class_weights(y[dev])
    normalized,mean,scale=standardize(embedding,train)
    counts={s:{l:int(np.sum(unanimous & (splits==s) & (y==j))) for j,l in enumerate(LABELS)} for s in ['train','dev','test']}
    protocol=dict(seed=SEED, labels=LABELS, counts=counts,
        n_unanimous=int(unanimous.sum()), n_all=int(len(records)),
        baseline_manifest_sha256=digest(manifest), embedding_identity=identity,
        model='Frozen 1024-D encoder + fresh 64-unit Tanh MLP, seven outputs',
        balancing='Full-batch weighted CE. Weight[c]=N_train/(7*n_train[c]); each class has exactly 1/7 objective mass.',
        class_weights=dict(zip(LABELS,train_weights.tolist())),
        controls=['unanimous_unweighted','unanimous_balanced','existing_all_softlabel_head'],
        selection='Both new heads use unanimous dev macro class CE (equal class contribution); save best before test.',
        hyperparameters=dict(max_epochs=150,patience=20,lr=.0015,weight_decay=.0001,threads=4),
        evaluation='Same existing test IDs; unanimous subset and full soft-label test, no resampling or test weighting.',
        scaler='Fit only unanimous original train; identical for both new heads.',
        encoder_fine_tuned=False,device='cpu',torch=torch.__version__,
        limitations=['Exploratory internal split; previously examined test; no speaker-independent or external-validation claim.',
                     'Unanimous subset changes population and has very few surprise samples.',
                     'Class balancing changes training prior; output probabilities are not calibrated natural-prevalence soft labels.',
                     'Unanimous targets are one-hot, not annotator-disagreement targets.',
                     'Existing model and production configuration remain unchanged.'])
    save(output/'protocol.json',protocol)
    with (output/'subset_manifest.jsonl').open('w',encoding='utf8') as stream:
        for r, keep in zip(records,unanimous):
            if keep: stream.write(json.dumps(r,ensure_ascii=False)+'\n')
    print(json.dumps(dict(counts=counts,class_weights=protocol['class_weights']),ensure_ascii=True),flush=True)
    xt=torch.tensor(normalized[train]); yt=torch.tensor(y[train],dtype=torch.long)
    xd=torch.tensor(normalized[dev]); yd=torch.tensor(y[dev],dtype=torch.long)
    wt=torch.tensor(train_weights,dtype=torch.float32)
    wd=torch.tensor(dev_weights,dtype=torch.float32)
    curves=[]; models={}; selections={}
    start=time.perf_counter()
    for name,balanced in [('unanimous_unweighted',False),('unanimous_balanced',True)]:
        torch.manual_seed(SEED)
        model=make_head('mlp64',1024)
        optimizer=torch.optim.Adam(model.parameters(),lr=.0015,weight_decay=.0001)
        best=float('inf'); best_epoch=0; best_state=None
        for epoch in range(1,151):
            model.train(); optimizer.zero_grad()
            loss=F.cross_entropy(model(xt),yt,weight=wt if balanced else None)
            loss.backward(); optimizer.step(); model.eval()
            with torch.no_grad():
                dev_loss=float(F.cross_entropy(model(xd),yd,weight=wd))
            if not np.isfinite(dev_loss): raise ValueError('Nonfinite dev loss')
            curves.append(dict(model=name,epoch=epoch,train_objective=float(loss.detach()),dev_macro_ce=dev_loss))
            if dev_loss<best:
                best=dev_loss;best_epoch=epoch
                best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
            if epoch%25==0: print(f'{name} epoch={epoch} dev_macro_ce={dev_loss:.5f}',flush=True)
            if epoch-best_epoch>=20: break
        model.load_state_dict(best_state);model.eval()
        selections[name]=dict(best_epoch=best_epoch,epochs_run=epoch,dev_macro_ce=best)
        checkpoint=dict(model_name=name,kind='mlp64',width=1024,feature_mode='embedding',
            state_dict=best_state,mean=torch.tensor(mean),scale=torch.tensor(scale),labels=LABELS,
            split_manifest_sha256=digest(manifest),embedding_revision=REVISION,
            best_epoch=best_epoch,training_population='unanimous_original_train',
            class_weights=torch.tensor(train_weights if balanced else np.ones(7)),balanced=balanced)
        torch.save(checkpoint,output/(name+'.pt'))
        models[name]=model
    save(output/'selection_before_test.json',selections)
    write_csv(output/'learning_curves.csv',curves)
    oldpath=base/'heads/embedding_mlp64.pt'
    old=torch.load(oldpath,map_location='cpu',weights_only=True)
    if old['split_manifest_sha256']!=digest(manifest) or old['labels']!=LABELS:
        raise ValueError('Baseline checkpoint identity mismatch')
    baseline=make_head('mlp64',1024);baseline.load_state_dict(old['state_dict']);baseline.eval()
    test_records=[r for r,k in zip(records,test) if k]
    groups=[];results={};predictions={};checks={}
    for name,model in [*models.items(),('existing_all_softlabel_head',baseline)]:
        features=normalized[test] if name in models else ((embedding[test]-old['mean'].numpy())/old['scale'].numpy()).astype(np.float32)
        with torch.no_grad(): p=torch.softmax(model(torch.tensor(features)),1).numpy()
        assert np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-6)
        predictions[name]=p
        results[name]={}
        for scope,mask in [('full_test',np.ones(test.sum(),bool)),('unanimous_test',unanimous[test])]:
            rec=[r for r,k in zip(test_records,mask) if k]
            metric,strata=evaluate(rec,q[test][mask],p[mask],name+'_'+scope,output)
            results[name][scope]=metric
            groups.extend(dict(scope=scope,**r) for r in strata)
        if name in models:
            ck=torch.load(output/(name+'.pt'),map_location='cpu',weights_only=True)
            restored=make_head(ck['kind'],ck['width']);restored.load_state_dict(ck['state_dict']);restored.eval()
            with torch.no_grad(): reloaded=torch.softmax(restored(torch.tensor(features)),1).numpy()
            np.testing.assert_allclose(p,reloaded,atol=1e-6)
            checks[name]='checkpoint reloaded predictions match'
    # Check original head reproduction against saved predictions on exact test IDs.
    import csv
    with (base/'heads/embedding_test_predictions.csv').open(encoding='utf-8-sig') as stream:
        saved={(r['dataset'],r['wav_id']):r for r in csv.DictReader(stream)}
    expected=np.array([[float(saved[(r['dataset'],r['wav_id'])]['pred_'+l]) for l in LABELS] for r in test_records])
    np.testing.assert_allclose(predictions['existing_all_softlabel_head'],expected,atol=1e-6,rtol=1e-5)
    checks['existing_head']='reproduces existing saved test predictions'
    per_class=[]
    for name,p in predictions.items():
        pred=p.argmax(1)
        for scope,mask in [('unanimous_test',unanimous[test]),('full_test_majority',q[test].max(1)>=.6)]:
            truth=q[test].argmax(1)
            for j,l in enumerate(LABELS):
                support=int(np.sum(mask & (truth==j)))
                tp=int(np.sum(mask & (truth==j) & (pred==j)))
                predicted=int(np.sum(mask & (pred==j)))
                per_class.append(dict(model=name,scope=scope,label=l,support=support,predicted=predicted,
                    recall=tp/support if support else None,precision=tp/predicted if predicted else 0,
                    f1=2*tp/(support+predicted) if support+predicted else 0))
    write_csv(output/'per_class_metrics.csv',per_class)
    predrows=[]
    for i,r in enumerate(test_records):
        predrows.append(dict(dataset=r['dataset'],wav_id=r['wav_id'],unanimous=bool(unanimous[test][i]),
            **{'target_'+l:float(v) for l,v in zip(LABELS,r['target'])},
            **{name+'_'+l:float(p[i,j]) for name,p in predictions.items() for j,l in enumerate(LABELS)}))
    write_csv(output/'test_predictions.csv',predrows)
    write_csv(output/'test_stratified_metrics.csv',groups)
    result=dict(metrics=results,selected=selections,verification=checks,elapsed_seconds=time.perf_counter()-start,
        existing_head_sha256=digest(oldpath),production_updated=False)
    save(output/'summary.json',result)
    lines=['# 만장일치·감정 균형 embedding 학습','',
        '고정 encoder의 기존 1024차원 embedding으로 새 MLP64 head를 학습했다. 기존 분할을 유지하고 5명 만장일치 음성만 train/dev에 사용했다. 기존 모델은 변경하지 않았다.','',
        '균형 모델은 각 감정의 평균 loss를 1/7씩 반영한다. 데이터 삭제·합성·test 복제 없이 학습 목표에서만 균형을 맞췄다. 같은 만장일치 자료를 가중치 없이 학습한 대조군도 포함했다. 두 새 모델은 동일 초기값·구조·scaler와 dev macro CE 선택 규칙을 사용한다.','',
        '| label | train | dev | test | 균형 train weight |','|---|---:|---:|---:|---:|']
    for l in LABELS:
        lines.append(f"| {l} | {counts['train'][l]} | {counts['dev'][l]} | {counts['test'][l]} | {protocol['class_weights'][l]:.3f} |")
    for scope in ['unanimous_test','full_test']:
        lines+=['',f'## {scope}','','| 모델 | CE ↓ | Brier ↓ | majority macro-F1 ↑ | UAR ↑ |','|---|---:|---:|---:|---:|']
        for name,m in results.items():
            d,h=m[scope]['distribution'],m[scope]['strict_majority']
            lines.append(f"| {name} | {d['soft_cross_entropy']:.4f} | {d['brier_sum_classes']:.4f} | {h['macro_f1']:.4f} | {h['uar_present_classes']:.4f} |")
    lines+=['','## 한계','',*['- '+s for s in protocol['limitations']], '',
        '만장일치 test와 전체 test는 서로 다른 모집단이다. 모델 간 비교는 같은 표 안에서 한다. 전체 test의 hard 지표는 3표 이상 다수결 집단, soft 지표는 전체 평가자 분포 기준이다. 만장일치 loss는 일반적인 hard cross-entropy와 같다.','',
        '새 모델: unanimous_balanced.pt. 전처리 mean/scale과 label 순서는 checkpoint에 포함돼 있다. 배포 설정은 자동 변경하지 않았다. CPU 실행이며 encoder 재추론/재학습은 없다. 감정별 세부 지표는 per_class_metrics.csv에 있다.','',
        '재현: 프로젝트 루트에서 `.venv/Scripts/python.exe "fine tuning/train_unanimous_balanced.py"`. 기존 완료 폴더가 있으면 덮어쓰지 않는다.','']
    (output/'README.md').write_text('\n'.join(lines),encoding='utf8')
    print(json.dumps(result,ensure_ascii=True),flush=True)


if __name__=='__main__':main()
