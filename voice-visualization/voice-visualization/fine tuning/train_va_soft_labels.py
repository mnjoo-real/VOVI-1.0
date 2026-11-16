"""Exploratory seven-emotion soft-label baseline on frozen V/A, never emoji targets."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import time

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parent
LABELS = ['happiness', 'angry', 'disgust', 'fear', 'neutral', 'sadness', 'surprise']
YEARS = ['4차년도', '5차년도', '5차년도_2차']
SEED = 20261015


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def write_csv(path, rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def soft_ce(logits, targets):
    return -(targets * torch.log_softmax(logits, dim=1)).sum(dim=1).mean()


def assign_splits(records, seed=SEED):
    """No annotator-row split; reject duplicate hashes rather than leak them."""
    hashes = [r['audio_sha256'] for r in records]
    if len(set(hashes)) != len(hashes):
        raise ValueError('Duplicate audio SHA: group and audit before splitting')
    groups = {}
    for i, record in enumerate(records):
        groups.setdefault((record['dataset'], record['stratum_label']), []).append(i)
    splits = np.full(len(records), 'train', dtype='<U5')
    for key, indices in sorted(groups.items()):
        indices.sort(key=lambda i: hashlib.sha256(f"{seed}:{records[i]['audio_sha256']}".encode()).hexdigest())
        n = len(indices)
        if n < 3:
            continue
        n_dev = n_test = max(1, int(n*.15))
        n_train = n - n_dev - n_test
        splits[indices[n_train:n_train+n_dev]] = 'dev'
        splits[indices[n_train+n_dev:]] = 'test'
    return splits


def load_records(base):
    records, sources, excluded = [], [], []
    for year in YEARS:
        path = base/year/'va_records.jsonl'
        sources.append(dict(dataset=year, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        ids = set()
        for line in path.read_text(encoding='utf-8').splitlines():
            r = json.loads(line)
            if r['wav_id'] in ids:
                raise ValueError('Duplicate recording ID within year')
            ids.add(r['wav_id'])
            p = r['prediction']
            if p['status'] != 'ok':
                excluded.append(dict(dataset=year, wav_id=r['wav_id'], status=p['status']))
                continue
            votes = Counter(r['votes'])
            if len(r['votes']) != 5 or set(votes)-set(LABELS) or any(votes[k] != r['vote_counts'][k] for k in LABELS):
                raise ValueError('Invalid five-vote annotations')
            q = [votes[k]/5 for k in LABELS]
            top = max(votes.values())
            winners = [k for k in LABELS if votes[k] == top]
            features = [float(p[k]) for k in ['valence', 'arousal']]
            if not all(math.isfinite(v) for v in features):
                raise ValueError('Nonfinite features')
            records.append(dict(dataset=year, wav_id=r['wav_id'], audio_sha256=p['audio_sha256'],
                stratum_label=winners[0] if len(winners) == 1 else 'tie',
                majority_label=winners[0] if top >= 3 else None, top_votes=top,
                annotation_group=r['group'], votes=r['votes'], intensities=r['intensities'],
                features=features, target=q))
    return records, sources, excluded


def make_head(name):
    if name == 'linear':
        return torch.nn.Linear(2, len(LABELS))
    if name == 'mlp16':
        return torch.nn.Sequential(torch.nn.Linear(2, 16), torch.nn.Tanh(), torch.nn.Linear(16, len(LABELS)))
    raise ValueError(name)


def fit(name, x_train, q_train, x_dev, q_dev, output):
    torch.manual_seed(SEED)
    model = make_head(name)
    rate = .03 if name == 'linear' else .01
    optimizer = torch.optim.Adam(model.parameters(), lr=rate, weight_decay=.0001)
    best, best_epoch, state, curve = math.inf, 0, None, []
    for epoch in range(1, 301):
        model.train(); optimizer.zero_grad()
        loss = soft_ce(model(x_train), q_train)
        loss.backward(); optimizer.step()
        model.eval()
        with torch.no_grad():
            dev = float(soft_ce(model(x_dev), q_dev))
        curve.append(dict(model=name, epoch=epoch, train_ce_before_step=float(loss.detach()), dev_ce=dev))
        if dev < best:
            best, best_epoch = dev, epoch
            state = {k: v.detach().clone() for k,v in model.state_dict().items()}
        if epoch % 50 == 0:
            print(f'{name} epoch={epoch} dev_CE={dev:.6f}', flush=True)
        if epoch - best_epoch >= 40:
            break
    model.load_state_dict(state); model.eval()
    torch.save(dict(model_name=name, state_dict=state, feature_order=['valence', 'arousal'],
                    labels=LABELS, seed=SEED, best_epoch=best_epoch), output/(name+'.pt'))
    return model, dict(model=name, best_epoch=best_epoch, epochs_run=len(curve), dev_ce=best,
                       learning_rate=rate, weight_decay=.0001, batch='full training set'), curve


def distribution_metrics(target, prediction):
    logp = np.log(np.clip(prediction, 1e-12, 1))
    entropy = -np.sum(target*np.log(np.clip(target, 1e-12, 1)), axis=1)
    ce = -np.sum(target*logp, axis=1)
    # Brier = sum of seven squared distribution errors, averaged over recordings.
    return dict(n=len(target), soft_cross_entropy=float(ce.mean()),
                target_entropy=float(entropy.mean()), kl_target_to_prediction=float((ce-entropy).mean()),
                brier_sum_classes=float(np.square(target-prediction).sum(axis=1).mean()),
                expected_vote_agreement=float(target[np.arange(len(target)), prediction.argmax(axis=1)].mean()))


def hard_metrics(records, prediction):
    mask = np.array([r['majority_label'] is not None for r in records])
    if not mask.any():
        return dict(n=0, macro_f1=None, uar_present_classes=None, accuracy=None), np.zeros((7,7), dtype=int)
    truth = np.array([LABELS.index(r['majority_label']) for r in records if r['majority_label'] is not None])
    pred = prediction[mask].argmax(axis=1)
    cm = confusion_matrix(truth, pred, labels=range(7))
    present = cm.sum(axis=1)>0
    return dict(n=len(truth), macro_f1=float(f1_score(truth,pred,labels=range(7),average='macro',zero_division=0)),
                uar_present_classes=float((cm.diagonal()[present]/cm.sum(axis=1)[present]).mean()),
                n_present_classes=int(present.sum()), accuracy=float((truth==pred).mean())), cm


def evaluate(records, q, prediction, name, output):
    overall = distribution_metrics(q,prediction)
    hard, cm = hard_metrics(records,prediction)
    write_csv(output/(name+'_majority_confusion.csv'),
              [dict(true_label=label,**{k:int(v) for k,v in zip(LABELS,row)}) for label,row in zip(LABELS,cm)])
    strata = []
    for field in ['dataset','top_votes','annotation_group']:
        for value in sorted(set(r[field] for r in records)):
            mask = np.array([r[field] == value for r in records])
            row = dict(model=name, grouping=field, group=str(value), **distribution_metrics(q[mask],prediction[mask]))
            hard_sub, _ = hard_metrics([r for r,m in zip(records,mask) if m],prediction[mask])
            row.update({'hard_'+k:v for k,v in hard_sub.items()}); strata.append(row)
    return dict(distribution=overall, strict_majority=hard), strata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=ROOT/'results/va-g4')
    parser.add_argument('--output',type=Path,default=ROOT/'results/soft-label-va-2026-10-15')
    args=parser.parse_args()
    if (args.output/'summary.json').exists():
        raise FileExistsError('Completed run exists; use a new output directory rather than repeatedly evaluating test')
    args.output.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    np.random.seed(SEED); torch.manual_seed(SEED)
    records,sources,excluded=load_records(args.results)
    splits=assign_splits(records)
    x=np.array([r['features'] for r in records],dtype=np.float32)
    q=np.array([r['target'] for r in records],dtype=np.float32)
    assert np.allclose(q.sum(axis=1),1)
    train,dev,test=[splits==k for k in ['train','dev','test']]
    mean=x[train].mean(axis=0); scale=x[train].std(axis=0)
    assert (scale>0).all()
    prior=q[train].mean(axis=0).astype(np.float64); prior/=prior.sum()
    inputs=torch.tensor((x-mean)/scale); targets=torch.tensor(q)
    protocol=dict(seed=SEED,labels=LABELS,feature_order=['valence','arousal'],sources=sources,
        counts=dict(Counter(splits.tolist())),excluded=excluded,
        input_space='Unmodified frozen audEERING regression outputs; no emoji targets',
        standardization=dict(mean=mean.tolist(),scale=scale.tolist(),fit_split='train',std_ddof=0),
        train_prior=prior.tolist(),
        split='Within year x unique top label/tie, seeded SHA order; approximately 70/15/15',
        speaker_independent=False,test_status='Exploratory internal holdout after prior whole-dataset descriptive inspection',
        selection='Lowest dev soft CE among training prior, linear and mlp16; test not consulted',
        software=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,device='cpu'))
    save(args.output/'protocol.json',protocol)
    with (args.output/'split_manifest.jsonl').open('w',encoding='utf-8') as stream:
        for r,split in zip(records,splits):
            stream.write(json.dumps({**r,'split':str(split)},ensure_ascii=False)+'\n')
    print('Frozen split:',protocol['counts'],flush=True)
    models={}; candidates=[dict(model='train_prior',dev_ce=distribution_metrics(q[dev],np.tile(prior,(dev.sum(),1)))['soft_cross_entropy'])]
    curves=[]
    for name in ['linear','mlp16']:
        model,info,curve=fit(name,inputs[train],targets[train],inputs[dev],targets[dev],args.output)
        models[name]=model; candidates.append(info); curves.extend(curve)
    write_csv(args.output/'learning_curves.csv',curves)
    selected=min(candidates,key=lambda c:c['dev_ce'])['model']
    save(args.output/'selection_before_test.json',dict(selected=selected,candidates=candidates))
    # Only the selected model and the fixed prior reference see the held-out test.
    test_records=[r for r,m in zip(records,test) if m]
    prior_test=np.tile(prior,(test.sum(),1))
    with torch.no_grad():
        prediction=prior_test if selected=='train_prior' else torch.softmax(models[selected](inputs[test]),dim=1).numpy()
    prior_metrics,prior_strata=evaluate(test_records,q[test],prior_test,'train_prior',args.output)
    chosen_metrics,chosen_strata=evaluate(test_records,q[test],prediction,'selected',args.output)
    write_csv(args.output/'test_stratified_metrics.csv',prior_strata+chosen_strata)
    rows=[]
    for r,p,reference in zip(test_records,prediction,prior_test):
        rows.append(dict(dataset=r['dataset'],wav_id=r['wav_id'],majority_label=r['majority_label'],
            top_votes=r['top_votes'],prediction=LABELS[int(p.argmax())],
            **{'target_'+k:v for k,v in zip(LABELS,r['target'])},
            **{'pred_'+k:float(v) for k,v in zip(LABELS,p)},
            **{'prior_'+k:float(v) for k,v in zip(LABELS,reference)}))
    write_csv(args.output/'test_predictions.csv',rows)
    result=dict(selected_model=selected,candidates=candidates,test=dict(train_prior=prior_metrics,selected=chosen_metrics),
        elapsed_seconds=time.perf_counter()-start,encoder_fine_tuned=False,emoji_training=False,
        limitations=['No speaker/session IDs; speaker-independent generalization unverified.',
                     'Prior whole-dataset inspection; exploratory internal test, not external validation.',
                     'Emotion vote targets are categorical distributions, not continuous VA truth.',
                     'Class/year imbalance retained; inspect stratified and per-class metrics.',
                     'This trains small heads only; the live provider is unchanged.'])
    save(args.output/'summary.json',result)
    lines=['# 1A: VA-only 7감정 soft-label 학습 결과','',
        '기존 frozen V/A 두 값으로만 학습했다. 목표는 평가자 5명의 감정 응답 분포다. encoder fine-tuning·emoji 학습·VA 회귀 정답 생성은 수행하지 않았다.','',
        f"분할: {protocol['counts']}. seed={SEED}. 화자 독립이 보장되지 않는 탐색적 내부 holdout이다.", '',
        '## 개발 집단에서 선택', '', '| model | best epoch | dev soft CE |','|---|---:|---:|']
    for c in candidates:
        lines.append(f"| {c['model']} | {c.get('best_epoch','N/A')} | {c['dev_ce']:.6f} |")
    lines += ['',f'선택 모델: **{selected}**. test를 보기 전에 selection_before_test.json으로 기록했다.','',
        '## Test: 선택 모델과 고정 prior', '',
        '| model | soft CE ↓ | Brier ↓ | expected vote agreement ↑ | majority macro-F1 ↑ | majority UAR ↑ |',
        '|---|---:|---:|---:|---:|---:|']
    for name,m in [('train_prior',prior_metrics),(selected,chosen_metrics)]:
        d,h=m['distribution'],m['strict_majority']
        lines.append(f"| {name} | {d['soft_cross_entropy']:.4f} | {d['brier_sum_classes']:.4f} | {d['expected_vote_agreement']:.4f} | {h['macro_f1']:.4f} | {h['uar_present_classes']:.4f} |")
    lines += ['', 'soft CE는 전체 음성의 응답 분포를 대상으로 계산한다. target entropy가 이 경험적 분포에 대한 최솟값이며, KL도 summary.json에 기록한다. Brier는 7개 클래스 제곱 오차의 합을 음성별로 평균한다.',
        'Hard 지표는 3표 이상 엄격 다수결 음성에만 계산한다. 2–2–1과 2–1–1–1을 임의 hard 정답으로 바꾸지 않는다. macro-F1은 7개 클래스, UAR은 해당 집단에 정답이 존재하는 클래스 기준이다.', '',
        '연차·최다 표 수·응답 조합별 결과는 `test_stratified_metrics.csv`, label별 결과는 `selected_majority_confusion.csv`에서 확인한다. 평가자 세기는 manifest에 보존하며 합의도로 치환하지 않는다.', '',
        '## 후속 단계', '',
        '동일 split_manifest의 고정 음성 encoder embedding으로 1B를 수행한다. VA-only 결과를 본 뒤 test 구성이나 hyperparameter를 바꿔 재평가하지 않는다. embedding 캐시와 작은 head를 우선 비교하고, encoder 미세조정은 별도 실험으로 둔다.', '',
        '## 재현과 파일', '',
        '저장소 루트: `.venv/Scripts/python.exe "fine tuning/train_va_soft_labels.py" --output "fine tuning/results/<new-run>"`', '',
        '- `protocol.json`, `split_manifest.jsonl`: 원본 해시, 전처리, 정답, 세기, 고정 분할',
        '- `linear.pt`, `mlp16.pt`: 학습된 head, feature/label 순서, best epoch',
        '- `learning_curves.csv`, `selection_before_test.json`: 학습 곡선과 dev 선택 근거',
        '- `summary.json`, `test_predictions.csv`, `test_stratified_metrics.csv`, `*_majority_confusion.csv`: 결과', '',
        '완료된 출력 디렉터리에서는 재실행을 거부해 우발적인 test 반복 평가를 막는다. 새 디렉터리로 같은 실험을 재현할 수 있으나 이를 새 독립 검증으로 세지 않는다.', '']
    (args.output/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=True,indent=2),flush=True)


if __name__=='__main__':
    main()
