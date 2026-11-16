"""Complete ten predeclared VA-only / VA+embedding dataset combinations."""
from collections import Counter
import json
import time
import numpy as np
import torch
from train_embedding_soft_labels import read_cache, standardize, make_head
from train_va_soft_labels import ROOT, LABELS, SEED, save, write_csv, make_head as make_va_head
from train_four_vote_versions import eligibility, neutral_minority_eligibility, balanced_soft_ce
from train_unanimous_balanced import equal_class_weights
from extract_frozen_embeddings import digest, REVISION
from build_ser_comparison_report import classification_metrics


def plan_masks(records):
    unanimous=np.array([len(set(r['votes']))==1 for r in records])
    clean=np.array([eligibility(r['votes'],False) for r in records])
    inclusive=np.array([eligibility(r['votes'],True) for r in records])
    neutral=np.array([neutral_minority_eligibility(r['votes']) for r in records])
    return {'D1U':unanimous,'D1B':unanimous,'D2':clean,'D3':inclusive,'D4':neutral}


def new_head(mode):
    return make_va_head('mlp16') if mode=='va_only' else make_head('mlp64',1026)


def main():
    output=ROOT/'results/remaining-feature-modes-2026-10-21'
    output.mkdir(exist_ok=False)
    base=ROOT/'results/embedding-7emotion-2026-10-15'
    manifest=base/'baseline_split_manifest.jsonl'
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    np.random.seed(SEED)
    print('Loading validated frozen embedding cache once for all ten runs.',flush=True)
    records,embedding,identity=read_cache(base/'cache/embeddings.sqlite',manifest)
    va=np.array([r['features'] for r in records],np.float32)
    q=np.array([r['target'] for r in records],np.float32)
    y=q.argmax(1);split=np.array([r['split'] for r in records]);masks=plan_masks(records)
    expected={'D1U':9617,'D1B':9617,'D2':13346,'D3':17515,'D4':12199}
    protocol=dict(seed=SEED,labels=LABELS,embedding_identity=identity,
        split_manifest_sha256=digest(manifest),encoder_fine_tuned=False,device='cpu',torch=torch.__version__,
        training_targets='Original five-rater categorical fractions; no hardening.',
        balancing='D1U unweighted. Other datasets: recording weight N/(7*n_majority_class), preserving soft targets.',
        dev_selection='All runs use majority-class balanced dev soft CE; D1 uses unanimous dev; D2-D4 use common inclusive >=4 dev, matching existing embedding runs.',
        normalization='Train-only per-dimension mean/std (ddof=0, floor 1e-6), same eligible train IDs as corresponding embedding run.',
        parameters=dict(va_only=dict(width=2,hidden=16,activation='Tanh',lr=.01,max_epochs=300,patience=40),
                        embedding_va=dict(width=1026,hidden=64,activation='Tanh',lr=.0015,max_epochs=150,patience=20),
                        optimizer='Adam',weight_decay=.0001,batch='full'),
        limitations=['Existing exploratory internal test previously examined; no independent external validation.',
            'One seed; no test-driven parameter or model changes. No deployment changes.',
            'VA-only and embedding modes retain their established different head sizes and training schedules; not a matched-capacity ablation.',
            'Balanced predictions are not calibrated annotator-disagreement probabilities.'])
    save(output/'protocol.json',protocol)
    selection={};model_paths={};start=time.perf_counter()
    for ds,eligible in masks.items():
        train=eligible & (split=='train')
        dev=(masks['D3'] if ds in ['D2','D3','D4'] else masks['D1B']) & (split=='dev')
        assert train.sum()==expected[ds] and not np.any(train & dev)
        # Verify exact population against the actual saved embedding experiment.
        subset={'D1U':('unanimous-balanced-2026-10-21','subset_manifest.jsonl'),
                'D1B':('unanimous-balanced-2026-10-21','subset_manifest.jsonl'),
                'D2':('four-vote-balanced-2026-10-21','exclude_mixed_subset_manifest.jsonl'),
                'D3':('four-vote-balanced-2026-10-21','include_mixed_subset_manifest.jsonl'),
                'D4':('neutral-minority-balanced-2026-10-21','neutral_minority_only_subset_manifest.jsonl')}[ds]
        prior=ROOT/'results'/subset[0]/subset[1]
        old=[json.loads(s) for s in prior.read_text(encoding='utf8').splitlines()]
        actual={(r['dataset'],r['wav_id'],r['split']) for r,k in zip(records,eligible) if k}
        assert actual=={(r['dataset'],r['wav_id'],r['split']) for r in old}
        class_weights=equal_class_weights(y[train]) if ds!='D1U' else np.ones(7)
        sw=class_weights[y[train]];dw=equal_class_weights(y[dev])[y[dev]]
        if ds!='D1U':np.testing.assert_allclose(np.bincount(y[train],weights=sw,minlength=7),train.sum()/7)
        counts={s:dict(Counter(LABELS[int(c)] for c in y[eligible & (split==s)])) for s in ['train','dev','test']}
        for mode,features in [('va_only',va),('embedding_va',np.concatenate([embedding,va],axis=1))]:
            name=ds+'_'+mode;directory=output/name;directory.mkdir()
            print(f'Training {name}: train={train.sum()} dev={dev.sum()}',flush=True)
            norm,mean,scale=standardize(features,train)
            settings=protocol['parameters'][mode]
            run_protocol=dict(dataset=ds,mode=mode,counts=counts,n_train=int(train.sum()),n_dev=int(dev.sum()),
                class_weights=dict(zip(LABELS,class_weights.tolist())),source_subset_sha256=digest(prior),
                split_manifest_sha256=digest(manifest),settings=settings,selection=protocol['dev_selection'])
            save(directory/'protocol.json',run_protocol)
            xt=torch.tensor(norm[train]);qt=torch.tensor(q[train]);wt=torch.tensor(sw,dtype=torch.float32)
            xd=torch.tensor(norm[dev]);qd=torch.tensor(q[dev]);wd=torch.tensor(dw,dtype=torch.float32)
            torch.manual_seed(SEED);model=new_head(mode)
            optimizer=torch.optim.Adam(model.parameters(),lr=settings['lr'],weight_decay=.0001)
            best=float('inf');best_epoch=0;state=None;curve=[]
            for epoch in range(1,settings['max_epochs']+1):
                model.train();optimizer.zero_grad()
                loss=balanced_soft_ce(model(xt),qt,wt);loss.backward();optimizer.step();model.eval()
                with torch.no_grad():dc=float(balanced_soft_ce(model(xd),qd,wd))
                if not np.isfinite(dc):raise ValueError('Nonfinite dev loss')
                curve.append(dict(epoch=epoch,train_objective=float(loss.detach()),dev_balanced_soft_ce=dc))
                if dc<best:
                    best=dc;best_epoch=epoch;state={k:v.detach().clone() for k,v in model.state_dict().items()}
                if epoch%50==0:print(f'{name} epoch={epoch} dev={dc:.6f}',flush=True)
                if epoch-best_epoch>=settings['patience']:break
            ck=dict(model_name=name,kind='mlp16' if mode=='va_only' else 'mlp64',
                width=features.shape[1],feature_mode=mode,state_dict=state,mean=torch.tensor(mean),scale=torch.tensor(scale),
                labels=LABELS,split_manifest_sha256=digest(manifest),embedding_revision=REVISION,
                best_epoch=best_epoch,dataset=ds,class_weights=torch.tensor(class_weights),seed=SEED)
            torch.save(ck,directory/'head.pt')
            write_csv(directory/'learning_curves.csv',curve)
            selection[name]=dict(best_epoch=best_epoch,epochs_run=epoch,dev_balanced_soft_ce=best)
            model_paths[name]=directory/'head.pt'
            save(directory/'selection_before_test.json',selection[name])
            print(f'Completed {name}: best_epoch={best_epoch}',flush=True)
    # All ten checkpoint choices are fixed before test inference begins.
    save(output/'selection_before_test.json',selection)
    test=split=='test';test_records=[r for r,k in zip(records,test) if k]
    qt=q[test];truth=qt.argmax(1)
    test_scopes=dict(full_test_majority=qt.max(1)>=.6,unanimous_test=qt.max(1)==1,
        clean_four_test=masks['D2'][test],inclusive_four_test=masks['D3'][test],neutral_minority_test=masks['D4'][test])
    summaries={};verification={}
    for name,path in model_paths.items():
        ck=torch.load(path,map_location='cpu',weights_only=True)
        features=va[test] if ck['feature_mode']=='va_only' else np.concatenate([embedding[test],va[test]],axis=1)
        inputs=(features-ck['mean'].numpy())/ck['scale'].numpy()
        model=new_head(ck['feature_mode']);model.load_state_dict(ck['state_dict']);model.eval()
        with torch.no_grad():p=torch.softmax(model(torch.tensor(inputs)),1).numpy()
        assert np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-6)
        rows=[dict(dataset=r['dataset'],wav_id=r['wav_id'],
            **{'target_'+l:float(v) for l,v in zip(LABELS,r['target'])},
            **{'pred_'+l:float(v) for l,v in zip(LABELS,probs)}) for r,probs in zip(test_records,p)]
        directory=path.parent;write_csv(directory/'test_predictions.csv',rows)
        metrics={}
        for scope,mask in test_scopes.items():
            m,cm=classification_metrics(truth[mask],p[mask].argmax(1))
            metrics[scope]={k:m[k] for k in ['n','weighted_accuracy','unweighted_accuracy','macro_f1','weighted_f1']}
            write_csv(directory/(scope+'_confusion.csv'),[dict(true_label=l,**dict(zip(LABELS,map(int,row)))) for l,row in zip(LABELS,cm)])
        save(directory/'summary.json',metrics);summaries[name]=metrics
        # Independent reconstruction of saved checkpoint and raw-feature normalization.
        restored=new_head(ck['feature_mode']);restored.load_state_dict(ck['state_dict']);restored.eval()
        with torch.no_grad():replayed=torch.softmax(restored((torch.tensor(features)-ck['mean'])/ck['scale']),1).numpy()
        np.testing.assert_allclose(p,replayed,atol=1e-6)
        verification[name]=dict(predictions_reproduced=True,checkpoint_sha256=digest(path),n_test=len(rows))
    save(output/'summary.json',dict(metrics=summaries,selection=selection,verification=verification,
        n_new_models=len(summaries),elapsed_seconds=time.perf_counter()-start,production_updated=False))
    print(json.dumps(dict(completed=len(summaries),full_test={k:v['full_test_majority'] for k,v in summaries.items()}),ensure_ascii=True),flush=True)


if __name__=='__main__':main()
