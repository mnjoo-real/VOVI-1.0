"""Soft-label temperature calibration and selective classification for 18 heads."""
from collections import defaultdict
import hashlib
import json
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from ser_model_catalog import ROOT,LABELS,catalog
from build_ser_comparison_report import write_csv

OUTPUT=ROOT/'results/ser-calibration-abstention-2026-10-21'
FIXED=dict(confidence=.65,margin=.15,force_abstain=False)
TARGET_ACCURACY=.8
MIN_ACCEPTED=100


def save(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')


def probabilities(logits,temperature=1.):
    if not np.isfinite(temperature) or temperature<=0:raise ValueError('Positive temperature required')
    scaled=np.asarray(logits,dtype=np.float64)/temperature
    return np.exp(scaled-logsumexp(scaled,axis=1,keepdims=True))


def fit_temperature(logits,q):
    def objective(log_t):
        z=logits/np.exp(log_t)
        return float(np.mean(logsumexp(z,axis=1)-np.sum(q*z,axis=1)))
    result=minimize_scalar(objective,bounds=(-3.,3.),method='bounded',options={'xatol':1e-8})
    choices=[(0.,objective(0.)),(-3.,objective(-3.)),(3.,objective(3.)),(float(result.x),float(result.fun))]
    log_t,loss=min(choices,key=lambda pair:pair[1])
    return dict(temperature=float(np.exp(log_t)),fit_soft_nll=loss,raw_fit_soft_nll=objective(0.),
                boundary=abs(log_t)>=2.99999,optimizer_success=bool(result.success))


def calibration_metrics(p,q):
    pred=p.argmax(1);confidence=p.max(1)
    majority=q.max(1)>=.6
    def bins(scores,targets):
        index=np.minimum((scores*15).astype(int),14)
        output=[];ece=0.
        for b in range(15):
            mask=index==b
            n=int(mask.sum())
            if n:
                mean_conf=float(scores[mask].mean());observed=float(targets[mask].mean())
                ece+=n/len(scores)*abs(mean_conf-observed)
            else:mean_conf=observed=None
            output.append(dict(bin=b,low=b/15,high=(b+1)/15,n=n,confidence=mean_conf,observed=observed))
        return float(ece),output
    soft_top,bsoft=bins(confidence,q[np.arange(len(q)),pred])
    hard_top,bhard=bins(confidence[majority],(pred[majority]==q[majority].argmax(1)).astype(float))
    classwise=float(np.mean([bins(p[:,j],q[:,j])[0] for j in range(7)]))
    return dict(n=len(q),soft_nll=float(-np.mean(np.sum(q*np.log(np.clip(p,1e-15,1)),1))),
                soft_brier=float(np.mean(np.sum((q-p)**2,1))),soft_top_ece=soft_top,
                soft_classwise_ece=classwise,hard_top_ece=hard_top,
                soft_reliability_bins=bsoft,hard_reliability_bins=bhard)


def accept(p,policy):
    if policy.get('force_abstain'):return np.zeros(len(p),bool)
    ordered=np.sort(p,axis=1)
    return (ordered[:,-1]>=policy['confidence']) & (ordered[:,-1]-ordered[:,-2]>=policy['margin'])


def choose_policy(p,q):
    majority=q.max(1)>=.6;truth=q.argmax(1);pred=p.argmax(1)
    best=None
    for confidence in np.round(np.arange(.2,.951,.05),2):
        for margin in np.round(np.arange(0.,.501,.05),2):
            policy=dict(confidence=float(confidence),margin=float(margin),force_abstain=False)
            accepted=accept(p,policy);hard=accepted & majority;n=int(hard.sum())
            if n<MIN_ACCEPTED:continue
            accuracy=float(np.mean(pred[hard]==truth[hard]))
            if accuracy<TARGET_ACCURACY:continue
            key=int(accepted.sum()),accuracy,-confidence,-margin
            if best is None or key>best[0]:
                best=(key,dict(**policy,dev_accepted_all=int(accepted.sum()),dev_accepted_hard=n,dev_wa=accuracy))
    if best is None:
        return dict(confidence=None,margin=None,force_abstain=True,dev_accepted_all=0,dev_accepted_hard=0,dev_wa=None,
                    reason='No dev policy meets target accuracy and minimum accepted count')
    return best[1]


def matrix_metrics(cm):
    """7 true labels, 7 predictions plus optional hold; holds count as misses."""
    support=cm.sum(1);predicted=cm[:,:7].sum(0);tp=np.diag(cm[:,:7]);n=int(cm.sum())
    if n==0:return dict(n=0,wa=None,ua=None,macro_f1=None,weighted_f1=None,present_classes=0)
    recall=np.divide(tp,support,out=np.zeros(7),where=support>0)
    f1=np.divide(2*tp,support+predicted,out=np.zeros(7),where=(support+predicted)>0)
    return dict(n=n,wa=float(tp.sum()/n),ua=float(recall.mean()),macro_f1=float(f1.mean()),
                weighted_f1=float(np.average(f1,weights=support)),present_classes=int((support>0).sum()))


def evaluate_policy(p,q,policy):
    accepted=accept(p,policy);majority=q.max(1)>=.6;truth=q.argmax(1);pred=p.argmax(1)
    cm=np.zeros((7,8),int)
    np.add.at(cm,(truth[majority],np.where(accepted[majority],pred[majority],7)),1)
    conditional=matrix_metrics(cm[:,:7]);effective=matrix_metrics(cm)
    perclass=[]
    for j,l in enumerate(LABELS):
        n=int(cm[j].sum());shown=int(cm[j,:7].sum())
        perclass.append(dict(label=l,n=n,n_displayed=shown,n_held=int(cm[j,7]),coverage=shown/n if n else None))
    return dict(n_all=len(q),n_displayed_all=int(accepted.sum()),coverage_all=float(accepted.mean()),
                n_hard=int(majority.sum()),n_displayed_hard=int(np.sum(accepted & majority)),
                coverage_hard=float(accepted[majority].mean()),conditional=conditional,effective=effective,
                per_class_coverage=perclass),cm


def main():
    if (OUTPUT/'summary.json').exists():raise FileExistsError('Completed calibration run exists')
    assert (OUTPUT/'logit_verification.json').is_file()
    rows=[json.loads(s) for s in (OUTPUT/'evaluation_manifest.jsonl').read_text(encoding='utf8').splitlines()]
    q=np.array([r['target'] for r in rows]);dev=np.array([r['split']=='dev' for r in rows]);test=~dev
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        if dev[i]:groups[r['dataset'],r['stratum_label']].append(i)
    cal=np.zeros(len(rows),bool);policy_dev=np.zeros(len(rows),bool)
    for indices in groups.values():
        ordered=sorted(indices,key=lambda i:hashlib.sha256(('calibration-v1:'+rows[i]['audio_sha256']).encode()).hexdigest())
        cal[ordered[:len(ordered)//2]]=True;policy_dev[ordered[len(ordered)//2:]]=True
    assert np.all((cal | policy_dev)==dev) and not np.any(cal & policy_dev) and not np.any((cal | policy_dev) & test)
    protocol=dict(method='Scalar positive temperature scaling, soft-label NLL, unweighted natural calibration frequency.',
        bounds=dict(min_temperature=float(np.exp(-3)),max_temperature=float(np.exp(3))),
        n_calibration=int(cal.sum()),n_policy_dev=int(policy_dev.sum()),n_test=int(test.sum()),
        split='Original dev stratified by year and original stratum label, deterministic SHA order halves.',
        fixed_policy=FIXED,tuned_policy=dict(target_dev_hard_accuracy=TARGET_ACCURACY,min_dev_hard_accepted=MIN_ACCEPTED,
            confidence_grid='0.20..0.95 step0.05',margin_grid='0.00..0.50 step0.05',
            selection='Maximize all-recording policy-dev coverage; ties: higher majority accuracy, lower thresholds; no feasible choice => hold all.'),
        ece_bins=15,labels=LABELS,
        limitations=['Original dev was already used for checkpoint selection: calibration subset is not fresh independent validation.',
            'Test previously inspected in earlier experiments; results remain exploratory.',
            'Soft calibration models a randomly selected rater label, not majority-label correctness; report both soft and hard ECE.',
            '80% dev accuracy is an engineering comparison target, not a test guarantee or statistical risk bound.',
            'Temperature preserves argmax: unrestricted WA/UA/F1 and confusion matrices remain unchanged.',
            'All 18 heads stay frozen; no production provider or threshold setting is updated.',
            'Audio gating and final emoji suitability are not evaluated; display means emotion-head eligibility only.'])
    save(OUTPUT/'protocol.json',protocol)
    write_csv(OUTPUT/'dev_fold_manifest.csv',[dict(dataset=r['dataset'],wav_id=r['wav_id'],audio_sha256=r['audio_sha256'],
        fold='calibration' if cal[i] else 'policy_dev') for i,r in enumerate(rows) if dev[i]])
    params={};test_probabilities={}
    # Freeze all temperatures and thresholds before test metrics are computed.
    for entry in catalog():
        ident=entry['id'];logits=np.load(OUTPUT/'logits'/(ident+'.npz'))['logits'].astype(float)
        temp=fit_temperature(logits[cal],q[cal]);t=temp['temperature']
        selected=choose_policy(probabilities(logits[policy_dev],t),q[policy_dev])
        params[ident]=dict(**temp,policy=selected)
        raw=probabilities(logits[test]);scaled=probabilities(logits[test],t)
        assert np.array_equal(raw.argmax(1),scaled.argmax(1))
        test_probabilities[ident]=(raw,scaled)
        print(f'{ident}: T={t:.4f}, policy={selected["confidence"]}/{selected["margin"]}, hold_all={selected["force_abstain"]}',flush=True)
    save(OUTPUT/'parameters_before_test.json',params)
    calibration_rows=[];selection_rows=[];confusions=[];perclass=[];models={};reliability=[]
    no_hold=dict(confidence=0.,margin=0.,force_abstain=False)
    for entry in catalog():
        ident=entry['id'];directory=OUTPUT/ident;directory.mkdir()
        raw,scaled=test_probabilities[ident];models[ident]=dict(dataset=entry['dataset'],mode=entry['mode'],parameters=params[ident],calibration={},policies={})
        for stage,p in [('raw',raw),('calibrated',scaled)]:
            c=calibration_metrics(p,q[test]);models[ident]['calibration'][stage]=c
            calibration_rows.append(dict(model=ident,stage=stage,**{k:v for k,v in c.items() if not isinstance(v,list)}))
            for kind in ['soft','hard']:
                reliability.extend(dict(model=ident,stage=stage,kind=kind,**b) for b in c[kind+'_reliability_bins'])
        policies=[('raw_all',raw,no_hold),('calibrated_all',scaled,no_hold),
                  ('raw_fixed',raw,FIXED),('calibrated_fixed',scaled,FIXED),('calibrated_dev_policy',scaled,params[ident]['policy'])]
        saved_arrays={}
        for name,p,policy in policies:
            metrics,cm=evaluate_policy(p,q[test],policy);models[ident]['policies'][name]=metrics
            selection_rows.append(dict(model=ident,policy=name,coverage_all=metrics['coverage_all'],coverage_hard=metrics['coverage_hard'],
                n_displayed_hard=metrics['n_displayed_hard'],**{'conditional_'+k:v for k,v in metrics['conditional'].items()},
                **{'effective_'+k:v for k,v in metrics['effective'].items()}))
            perclass.extend(dict(model=ident,policy=name,**r) for r in metrics['per_class_coverage'])
            for i,l in enumerate(LABELS):
                for j,pred in enumerate(LABELS+['hold']):
                    confusions.append(dict(model=ident,policy=name,true_label=l,predicted_label=pred,count=int(cm[i,j]),
                        row_normalized=float(cm[i,j]/cm[i].sum())))
            saved_arrays[name+'_confusion']=cm
            saved_arrays[name+'_accepted']=accept(p,policy)
        np.savez_compressed(directory/'test_probabilities.npz',raw=raw,calibrated=scaled,**saved_arrays)
        save(directory/'summary.json',models[ident])
    write_csv(OUTPUT/'calibration_metrics.csv',calibration_rows)
    write_csv(OUTPUT/'display_metrics.csv',selection_rows)
    write_csv(OUTPUT/'confusion_matrices.csv',confusions)
    write_csv(OUTPUT/'per_class_display.csv',perclass)
    write_csv(OUTPUT/'reliability_bins.csv',reliability)
    save(OUTPUT/'summary.json',dict(protocol=protocol,models=models))
    print('Completed calibration and abstention evaluation for all 18 models.',flush=True)


if __name__=='__main__':main()
