"""Balanced 4/5+ soft-label heads, excluding vs including mixed nonneutral votes."""
from collections import Counter
import argparse
import csv
import json
import time
import numpy as np
import torch
from train_embedding_soft_labels import read_cache, standardize, make_head
from train_unanimous_balanced import equal_class_weights
from train_va_soft_labels import ROOT, LABELS, SEED, evaluate, write_csv, save
from extract_frozen_embeddings import digest, REVISION


def eligibility(votes, include_mixed):
    if len(votes)!=5 or set(votes)-set(LABELS):
        raise ValueError('Expected five valid emotion votes')
    counts=Counter(votes)
    return max(counts.values())>=4 and (include_mixed or len(set(votes)-{'neutral'})<=1)


def balanced_soft_ce(logits, targets, sample_weights):
    loss=-(targets*torch.log_softmax(logits,dim=1)).sum(1)
    return (loss*sample_weights).sum()/sample_weights.sum()


def neutral_minority_eligibility(votes):
    """All unanimous votes, or nonneutral four + neutral one, and nothing else."""
    if len(votes)!=5 or set(votes)-set(LABELS):
        raise ValueError('Expected five valid emotion votes')
    counts=Counter(votes)
    return len(counts)==1 or (counts['neutral']==1 and max(counts.values())==4)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--neutral-minority-only',action='store_true')
    args=parser.parse_args()
    output=ROOT/('results/neutral-minority-balanced-2026-10-21' if args.neutral_minority_only else 'results/four-vote-balanced-2026-10-21')
    output.mkdir(exist_ok=False)
    base=ROOT/'results/embedding-7emotion-2026-10-15'
    manifest=base/'baseline_split_manifest.jsonl'
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    np.random.seed(SEED)
    records,embedding,identity=read_cache(base/'cache/embeddings.sqlite',manifest)
    q=np.array([r['target'] for r in records],np.float32)
    y=q.argmax(1); split=np.array([r['split'] for r in records])
    masks={name:np.array([eligibility(r['votes'],mixed) for r in records])
           for name,mixed in [('exclude_mixed',False),('include_mixed',True)]}
    assert np.all(~masks['exclude_mixed'] | masks['include_mixed'])
    clean_mask=masks['exclude_mixed'].copy()
    inclusive_mask=masks['include_mixed'].copy()
    if args.neutral_minority_only:
        masks={'neutral_minority_only':np.array([neutral_minority_eligibility(r['votes']) for r in records])}
        assert np.all(~masks['neutral_minority_only'] | clean_mask)
    unanimous=q.max(1)==1;test=split=='test'
    # A common dev population and common selection rule avoids comparing different dev tasks.
    dev=(split=='dev') & inclusive_mask
    dev_weights=equal_class_weights(y[dev])[y[dev]]
    counts={name:{s:{l:int(np.sum(mask & (split==s) & (y==j))) for j,l in enumerate(LABELS)}
                  for s in ['train','dev','test']} for name,mask in masks.items()}
    protocol=dict(seed=SEED,labels=LABELS,counts=counts,
        split_manifest_sha256=digest(manifest),embedding_identity=identity,
        target='Original five-vote soft label retained; 4:1 remains 0.8/0.2. No majority hardening.',
        definitions=dict(exclude_mixed='top votes >=4 and at most one distinct nonneutral emotion',
                         include_mixed='top votes >=4 regardless of minor emotion',
                         neutral_minority_only='All unanimous votes including neutral5, plus nonneutral4 + neutral1; exclude neutral4 + nonneutral1 and mixed nonneutral4:1.'),
        active_versions=list(masks),
        balancing='Recording weight N/(7*n_majority_class), per-record soft CE; equal contribution by majority class, not exact equal target-label mass.',
        selection='Both heads: common inclusive >=4 dev population; majority-class balanced soft CE. Freeze before any test evaluation.',
        scaler='Each version fits mean/std only on its eligible original train.',
        hyperparameters=dict(kind='mlp64',width=1024,lr=.0015,weight_decay=.0001,max_epochs=150,patience=20),
        evaluation='All heads on identical full test, unanimous test, clean >=4 test, inclusive >=4 test.',
        encoder_fine_tuned=False,device='cpu',torch=torch.__version__,
        limitations=['Previously examined exploratory internal split; not independent external evaluation.',
                     'Speaker/session independence unknown; rare emotion and year imbalance remain.',
                     'Balanced objective changes training prior; softmax is not calibrated annotator disagreement.',
                     'One seed, no test-based parameter changes or deployment.'])
    save(output/'protocol.json',protocol)
    print(json.dumps(counts,ensure_ascii=True),flush=True)
    models={};selection={};curves=[];start=time.perf_counter()
    for name,mask in masks.items():
        train=(split=='train') & mask
        norm,mean,scale=standardize(embedding,train)
        class_weights=equal_class_weights(y[train]);sw=class_weights[y[train]]
        assert np.allclose(np.bincount(y[train],weights=sw,minlength=7),train.sum()/7)
        with (output/(name+'_subset_manifest.jsonl')).open('w',encoding='utf8') as stream:
            for r,keep in zip(records,mask):
                if keep:stream.write(json.dumps(r,ensure_ascii=False)+'\n')
        torch.manual_seed(SEED);model=make_head('mlp64',1024)
        optimizer=torch.optim.Adam(model.parameters(),lr=.0015,weight_decay=.0001)
        xt=torch.tensor(norm[train]);qt=torch.tensor(q[train]);wt=torch.tensor(sw,dtype=torch.float32)
        xd=torch.tensor(norm[dev]);qd=torch.tensor(q[dev]);wd=torch.tensor(dev_weights,dtype=torch.float32)
        best=float('inf');state=None;best_epoch=0
        for epoch in range(1,151):
            model.train();optimizer.zero_grad()
            loss=balanced_soft_ce(model(xt),qt,wt);loss.backward();optimizer.step();model.eval()
            with torch.no_grad(): dc=float(balanced_soft_ce(model(xd),qd,wd))
            if not np.isfinite(dc):raise ValueError('Nonfinite loss')
            curves.append(dict(model=name,epoch=epoch,train_balanced_soft_ce=float(loss.detach()),common_dev_balanced_soft_ce=dc))
            if dc<best:
                best=dc;best_epoch=epoch;state={k:v.detach().clone() for k,v in model.state_dict().items()}
            if epoch%25==0:print(f'{name} epoch={epoch} dev={dc:.5f}',flush=True)
            if epoch-best_epoch>=20:break
        model.load_state_dict(state);model.eval()
        selection[name]=dict(best_epoch=best_epoch,epochs_run=epoch,common_dev_balanced_soft_ce=best)
        ck=dict(model_name=name,kind='mlp64',width=1024,feature_mode='embedding',state_dict=state,
            mean=torch.tensor(mean),scale=torch.tensor(scale),labels=LABELS,
            split_manifest_sha256=digest(manifest),embedding_revision=REVISION,best_epoch=best_epoch,
            class_weights=torch.tensor(class_weights),balanced=True,training_population=name,
            target_policy=protocol['target'])
        torch.save(ck,output/(name+'.pt'))
        models[name]=output/(name+'.pt')
    save(output/'selection_before_test.json',selection)
    write_csv(output/'learning_curves.csv',curves)
    models['existing_all_softlabel']=base/'heads/embedding_mlp64.pt'
    models['previous_unanimous_balanced']=ROOT/'results/unanimous-balanced-2026-10-21/unanimous_balanced.pt'
    if args.neutral_minority_only:
        for version in ['exclude_mixed','include_mixed']:
            models['previous_'+version]=ROOT/('results/four-vote-balanced-2026-10-21/'+version+'.pt')
    scopes=dict(full_test=np.ones(test.sum(),bool),unanimous_test=unanimous[test],
                exclude_mixed_test=clean_mask[test],include_mixed_test=inclusive_mask[test])
    if args.neutral_minority_only:
        scopes['neutral_minority_only_test']=masks['neutral_minority_only'][test]
    test_records=[r for r,k in zip(records,test) if k]
    metrics={};groups=[];per_class=[];predictions={};verification={}
    for name,path in models.items():
        ck=torch.load(path,map_location='cpu',weights_only=True)
        assert ck['labels']==LABELS and ck['split_manifest_sha256']==digest(manifest)
        model=make_head(ck['kind'],ck['width']);model.load_state_dict(ck['state_dict']);model.eval()
        features=((embedding[test]-ck['mean'].numpy())/ck['scale'].numpy()).astype(np.float32)
        with torch.no_grad():p=torch.softmax(model(torch.tensor(features)),1).numpy()
        assert np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-6)
        predictions[name]=p;metrics[name]={}
        for scope,mask in scopes.items():
            rec=[r for r,k in zip(test_records,mask) if k]
            metric,strata=evaluate(rec,q[test][mask],p[mask],name+'_'+scope,output)
            metrics[name][scope]=metric;groups.extend(dict(scope=scope,**r) for r in strata)
            hard=mask & (q[test].max(1)>=.6);truth=q[test].argmax(1);pred=p.argmax(1)
            for j,l in enumerate(LABELS):
                support=int(np.sum(hard & (truth==j)));predicted=int(np.sum(hard & (pred==j)))
                tp=int(np.sum(hard & (truth==j) & (pred==j)))
                per_class.append(dict(model=name,scope=scope,label=l,support=support,predicted=predicted,
                    recall=tp/support if support else None,f1=2*tp/(support+predicted) if support+predicted else 0))
        if name in masks:
            reloaded=make_head('mlp64',1024);reloaded.load_state_dict(ck['state_dict']);reloaded.eval()
            with torch.no_grad():rp=torch.softmax(reloaded(torch.tensor(features)),1).numpy()
            np.testing.assert_allclose(p,rp,atol=1e-6)
        verification[name]=dict(checkpoint_sha256=digest(path),probabilities_valid=True)
    with (base/'heads/embedding_test_predictions.csv').open(encoding='utf-8-sig') as stream:
        old={(r['dataset'],r['wav_id']):r for r in csv.DictReader(stream)}
    expected=np.array([[float(old[(r['dataset'],r['wav_id'])]['pred_'+l]) for l in LABELS] for r in test_records])
    np.testing.assert_allclose(predictions['existing_all_softlabel'],expected,atol=1e-6,rtol=1e-5)
    write_csv(output/'per_class_metrics.csv',per_class);write_csv(output/'stratified_metrics.csv',groups)
    predrows=[dict(dataset=r['dataset'],wav_id=r['wav_id'],
        **{'target_'+l:float(v) for l,v in zip(LABELS,r['target'])},
        **{name+'_'+l:float(p[i,j]) for name,p in predictions.items() for j,l in enumerate(LABELS)}) for i,r in enumerate(test_records)]
    write_csv(output/'test_predictions.csv',predrows)
    summary=dict(metrics=metrics,selection=selection,verification=verification,
        scope_counts={s:int(m.sum()) for s,m in scopes.items()},elapsed_seconds=time.perf_counter()-start,production_updated=False)
    save(output/'summary.json',summary)
    if args.neutral_minority_only:
        lines=['# 중립 4명 조합 제외: 7감정 균형 학습','',
            '모든 만장일치(중립5 포함)와 비중립4+중립1만 포함한다. 중립4+비중립1 및 서로 다른 비중립 감정의 4:1은 제외했다. 기존 7출력 구조와 원래 0.8/0.2 soft label을 유지했다.', '',
            '감정별 균형 가중치는 train의 다수결 감정 빈도로 계산했다. 선택된 train에서만 scaler를 계산하고, 이전 두 버전과 동일한 inclusive 4명 이상 dev 집단·균형 soft CE로 checkpoint를 선택했다.','',
            '| label | train | dev (선별 집단) | test (선별 집단) |','|---|---:|---:|---:|']
        for l in LABELS:
            c=counts['neutral_minority_only']
            lines.append(f"| {l} | {c['train'][l]} | {c['dev'][l]} | {c['test'][l]} |")
    else:
        lines=['# 4명 이상 동의: 복합 비중립 감정 제외/포함 비교','',
        'Frozen embedding → 새 MLP64 head를 감정 균형 soft-label loss로 학습했다. 원래 4:1 타깃을 보존했다. 두 버전의 비교는 같은 test 집단 안에서 수행한다.','',
        '- exclude_mixed: 만장일치 + 4명 동의 중 비중립 감정 종류가 하나 이하. Angry4+Sadness1 제외, Angry4+Neutral1 및 Neutral4+Angry1 포함.',
        '- include_mixed: 만장일치 + 모든 4명 동의 조합.',
        '- 각 버전 train의 다수결 감정별 샘플 가중치로 7집단의 loss 기여를 1/7로 맞췄다. 원래 soft label을 유지하므로 타깃 득표량 자체가 정확히 1/7인 것은 아니다.',
        '- 스케일러는 버전별 해당 train만 사용한다. 공통 inclusive 4명 이상 dev에서 동일한 균형 soft CE로 checkpoint를 선택한 후 test를 평가했다.','',
        '| label | 제외 train | 포함 train | 제외 전체 | 포함 전체 |','|---|---:|---:|---:|---:|']
        for l in LABELS:
            lines.append(f"| {l} | {counts['exclude_mixed']['train'][l]} | {counts['include_mixed']['train'][l]} | {sum(counts['exclude_mixed'][s][l] for s in ['train','dev','test'])} | {sum(counts['include_mixed'][s][l] for s in ['train','dev','test'])} |")
    for scope in scopes:
        lines+=['',f'## {scope} (n={summary["scope_counts"][scope]})','',
                '| 모델 | soft CE ↓ | Brier ↓ | majority macro-F1 ↑ | UAR ↑ |','|---|---:|---:|---:|---:|']
        for name,result in metrics.items():
            d,h=result[scope]['distribution'],result[scope]['strict_majority']
            lines.append(f"| {name} | {d['soft_cross_entropy']:.4f} | {d['brier_sum_classes']:.4f} | {h['macro_f1']:.4f} | {h['uar_present_classes']:.4f} |")
    if args.neutral_minority_only:
        lines+=['','## 결과 해석','',
            '이번 실행에서 중립4+비중립1을 추가로 제외한 새 모델은 이전 제외 버전보다 전체 test macro-F1이 낮았다. 전체 soft-label 모델을 대체할 개선 근거는 확보되지 않았다. 기존 모델과 배포 설정은 유지했다.', '',
            '이전 제외 버전과 비교하면 비중립 주감정별 학습 수는 같고 중립 주감정 학습 수만 1,537개에서 만장일치 390개로 줄었다. 원본 분할·공통 dev·선택 기준·초기 seed·구조는 같지만 train scaler와 균형 가중치는 선별된 train에서 다시 계산했다. 한 번의 seed 결과로 일반화하지 않는다.','']
    if not args.neutral_minority_only:
        lines+=['','## 결과 해석','',
        '이번 실행에서는 복합 비중립 감정을 포함한 버전이 제외한 버전보다 모든 공통 test 집단에서 macro-F1이 높았다. 포함 버전은 기존 전체 soft-label 모델보다 전체 test macro-F1은 낮고 soft CE는 높았지만, UAR은 높았다. 감정별 평균 재현율과 정밀도·확률 오차 사이의 차이를 함께 고려해야 한다. 하나의 seed와 이미 탐색한 내부 test 결과이므로 확정적 우열이나 외부 성능을 주장하지 않는다.', '',
        '이전 만장일치 실험과는 학습 모집단뿐 아니라 soft 타깃과 checkpoint 선택 dev 집단도 다르다. 이전 실험 대비 변화의 원인을 데이터 추가 하나로 단정하지 않는다. 이번 제외/포함 두 버전은 공통 dev 집단·선택 규칙으로 비교했다.', '']
    lines+=['## 한계 및 파일','',*['- '+s for s in protocol['limitations']], '',
        '전체 test의 hard 지표는 3표 이상 다수결 5,481개에 대한 값이고 soft 지표는 6,585개 전체다. 4명 이상 및 만장일치 test 표는 해당 subset 전체에 대한 값이다.','',
        '새 모델: '+', '.join(name+'.pt' for name in masks)+'. mean/scale, label 순서와 split SHA를 포함한다. 기존 checkpoint와 배포 설정은 변경하지 않았다.', '',
        'protocol.json, selection_before_test.json, *_subset_manifest.jsonl, learning_curves.csv, per_class_metrics.csv, stratified_metrics.csv, test_predictions.csv, summary.json을 보존했다.', '',
        '재현: 프로젝트 루트에서 `.venv/Scripts/python.exe "fine tuning/train_four_vote_versions.py"'+(' --neutral-minority-only' if args.neutral_minority_only else '')+'`. 기존 결과 폴더에는 덮어쓰지 않는다.','']
    (output/'README.md').write_text('\n'.join(lines),encoding='utf8')
    print(json.dumps(summary,ensure_ascii=True),flush=True)


if __name__=='__main__':main()
