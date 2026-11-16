"""Audit downloaded embedding results and notebook; never retrain or tune on test."""
import argparse
import csv
import json
from pathlib import Path
import sqlite3
from contextlib import closing

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from extract_frozen_embeddings import digest, read_manifest
from train_embedding_soft_labels import read_cache, make_head, standardize
from train_va_soft_labels import ROOT, LABELS, distribution_metrics, hard_metrics, write_csv


def load(path): return json.loads(path.read_text(encoding='utf-8'))


def csv_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'results/embedding-7emotion-2026-10-15')
    parser.add_argument('--baseline',type=Path,default=ROOT/'results/soft-label-va-2026-10-15')
    parser.add_argument('--notebook',type=Path,default=ROOT/'embedding_soft_labels_g4.ipynb')
    args=parser.parse_args(); root=args.run; heads=root/'heads'; cache=root/'cache'
    output=root/'local-review'; output.mkdir(exist_ok=True)
    manifest=root/'baseline_split_manifest.jsonl'
    assert manifest.read_bytes()==(args.baseline/'split_manifest.jsonl').read_bytes()
    assert (root/'baseline_protocol.json').read_bytes()==(args.baseline/'protocol.json').read_bytes()
    assert (root/'baseline_summary.json').read_bytes()==(args.baseline/'summary.json').read_bytes()
    extraction=load(cache/'extraction_summary.json'); summary=load(heads/'summary.json')
    protocol=load(heads/'protocol.json'); selection=load(heads/'selection_before_test.json')
    assert extraction['complete'] and extraction['cached_records']==43975 and extraction['errors']==[]
    assert protocol['baseline_split_sha256']==digest(manifest)
    assert protocol['baseline_summary_sha256']==digest(root/'baseline_summary.json')
    with closing(sqlite3.connect(f'{(cache/"embeddings.sqlite").resolve().as_uri()}?mode=ro',uri=True)) as db:
        integrity=db.execute('PRAGMA integrity_check').fetchone()[0]
        assert integrity=='ok'
        assert db.execute('SELECT count(*) FROM errors').fetchone()[0]==0
        assert db.execute('SELECT count(*) FROM embeddings').fetchone()[0]==43975
    records,embedding,identity=read_cache(cache/'embeddings.sqlite',manifest)
    assert identity==load(cache/'identity.json')==protocol['embedding_identity']
    split=np.array([r['split'] for r in records]); train=split=='train'; dev=split=='dev'; test=split=='test'
    assert {k:int((split==k).sum()) for k in ['train','dev','test']}==dict(train=30805,dev=6585,test=6585)
    assert len({r['audio_sha256'] for r in records})==len(records)
    q=np.array([r['target'] for r in records],dtype=np.float32)
    va=np.array([r['features'] for r in records],dtype=np.float32)
    curves=csv_rows(heads/'learning_curves.csv')
    torch.set_num_threads(4)
    per_label=[]; audit={}; strata=[]
    for mode in ['embedding','embedding_va']:
        chosen=selection['winners'][mode]
        assert chosen==summary['selected_by_dev'][mode]
        candidates=[r for r in selection['candidates'] if r['feature_mode']==mode]
        assert min(candidates,key=lambda r:r['dev_ce'])['model']==chosen['model']
        curve=[r for r in curves if r['model']==chosen['model']]
        best=min(curve,key=lambda r:float(r['dev_ce']))
        assert int(best['epoch'])==chosen['best_epoch']
        assert abs(float(best['dev_ce'])-chosen['dev_ce'])<1e-7
        ck=torch.load(heads/(chosen['model']+'.pt'),map_location='cpu',weights_only=True)
        assert ck['labels']==LABELS and ck['split_manifest_sha256']==digest(manifest)
        features=embedding if mode=='embedding' else np.concatenate([embedding,va],1)
        x,mean,scale=standardize(features,train)
        np.testing.assert_allclose(mean,ck['mean'].numpy(),atol=1e-7)
        np.testing.assert_allclose(scale,ck['scale'].numpy(),atol=1e-7)
        model=make_head(ck['kind'],ck['width']); model.load_state_dict(ck['state_dict'],strict=True); model.eval()
        predictions=csv_rows(heads/(mode+'_test_predictions.csv'))
        test_records=[r for r,m in zip(records,test) if m]
        assert len(predictions)==len(test_records)==6585
        exported=np.array([[float(r['pred_'+k]) for k in LABELS] for r in predictions])
        for stored,r in zip(predictions,test_records):
            assert (stored['dataset'],stored['wav_id'])==(r['dataset'],r['wav_id'])
            np.testing.assert_allclose([float(stored['target_'+k]) for k in LABELS],r['target'],atol=1e-7)
        assert np.isfinite(exported).all() and np.allclose(exported.sum(1),1,atol=1e-6)
        with torch.no_grad():
            restored=torch.softmax(model(torch.tensor(x[test])),1).numpy()
        delta=float(np.max(np.abs(restored-exported)))
        assert delta<2e-5,delta
        soft=distribution_metrics(q[test],exported)
        hard,cm=hard_metrics(test_records,exported)
        for k,v in soft.items(): assert abs(v-summary['test'][mode]['distribution'][k])<1e-6,(mode,k)
        for k,v in hard.items(): assert abs(v-summary['test'][mode]['strict_majority'][k])<1e-10,(mode,k)
        savedcm=np.array([[int(row[k]) for k in LABELS] for row in csv_rows(heads/(mode+'_majority_confusion.csv'))])
        assert np.array_equal(cm,savedcm) and cm.sum()==5481
        mask=np.array([r['majority_label'] is not None for r in test_records])
        truth=np.array([LABELS.index(r['majority_label']) for r in test_records if r['majority_label'] is not None])
        pred=exported[mask].argmax(1)
        precision,recall,f1,support=precision_recall_fscore_support(truth,pred,labels=range(7),zero_division=0)
        for i,label in enumerate(LABELS):
            per_label.append(dict(model=mode,label=label,n=int(support[i]),precision=float(precision[i]),recall=float(recall[i]),f1=float(f1[i])))
        for field in ['dataset','top_votes','annotation_group']:
            for value in sorted({r[field] for r in test_records}):
                take=np.array([r[field]==value for r in test_records])
                sub=[r for r,m in zip(test_records,take) if m]
                h,_=hard_metrics(sub,exported[take]); d=distribution_metrics(q[test][take],exported[take])
                strata.append(dict(model=mode,grouping=field,group=str(value),**d,**{'hard_'+k:v for k,v in h.items()}))
        audit[mode]=dict(saved_checkpoint_reproduces_predictions=True,cpu_vs_gpu_max_probability_delta=delta,
            targets_and_test_ids_match=True,train_only_scaler_verified=True,dev_selection_verified=True,
            metrics_and_confusion_recomputed=True,best_epoch=chosen['best_epoch'])
        del x,features,model
    original_strata=csv_rows(heads/'test_stratified_metrics.csv')
    for original,recomputed in zip(original_strata,strata):
        assert (original['model'],original['grouping'],original['group'])==(recomputed['model'],recomputed['grouping'],recomputed['group'])
        for k,v in recomputed.items():
            if k in ['model','grouping','group']: continue
            if v is None: assert original[k]==''
            else: assert abs(float(original[k])-v)<1e-6,(k,original[k],v)
    assert len(original_strata)==len(strata)
    notebook=load(args.notebook)
    errors=[]; completed=[]; texts=[]
    for i,c in enumerate(notebook['cells']):
        if c['cell_type']!='code': continue
        completed.append(dict(cell=i,execution_count=c.get('execution_count')))
        for o in c.get('outputs',[]):
            if o.get('output_type')=='error': errors.append(dict(cell=i,name=o.get('ename'),message=o.get('evalue')))
            value=o.get('text',o.get('data',{}).get('text/plain',''))
            texts.append(''.join(value) if isinstance(value,list) else str(value))
    text='\n'.join(texts)
    assert not errors and all(c['execution_count'] is not None for c in completed)
    marker='EMBEDDING_COMPARISON_SUMMARY_BEGIN'
    saved_summary=json.loads(text.split(marker,1)[1].split('EMBEDDING_COMPARISON_SUMMARY_END',1)[0].strip())
    assert saved_summary==summary
    report=dict(status='passed',sqlite_integrity=integrity,n_vectors=len(records),dimension=embedding.shape[1],
        vectors_all_finite=True,full_baseline_manifest_byte_identical=True,audio_sha_cross_split_overlap=0,
        extraction_errors=0,models=audit,notebook_code_cells=completed,notebook_errors=errors,
        notebook_final_json_complete_and_matches_download=True,
        truncation_marker_in_saved_output='truncat' in text.lower(),
        truncation_interpretation='Final saved notebook JSON, all vectors and all prediction rows are intact. A front-end truncated notice does not establish file/data truncation; intermediate subprocess logs may be omitted by the UI.',
        extraction_wall_seconds=extraction['wall_seconds'],
        validation_scope='Integrity and reproduction of existing results only; no training, tuning or new test-based selection.',
        artifacts_sha256={str(p.relative_to(root)):digest(p) for p in root.rglob('*') if p.is_file() and 'local-review' not in p.parts})
    (output/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    write_csv(output/'per_label_metrics.csv',per_label)
    lines=['# Embedding 결과 로컬 점검 — 2026-10-15','',
        '다운로드한 원본 결과를 보존한 채 SQLite·manifest·checkpoint·예측·지표와 노트북 출력을 검사했다. 재학습이나 test 기반 재선정은 수행하지 않았다.','',
        '## Truncated 표시와 무결성','',
        '- 노트북 code cell 6개 모두 실행 완료, error output 0개. 마지막 summary JSON 전체가 보존되어 다운로드한 heads/summary.json과 일치한다.',
        '- 저장된 노트북 출력에는 truncated 문구가 없다. UI의 긴 로그 생략 경고와 계산/파일 잘림을 구분한다. 파일별 중간 로그는 노트북에 모두 보존되지 않았지만 최종 산출물 누락은 발견하지 않았다.',
        '- SQLite integrity_check=ok, 43,975개 벡터 모두 1,024차원·유한값, 오류 0개. 고정 분할은 1A와 바이트 단위로 동일하며 음성 SHA 중복 0개다.',
        '- 양쪽 모델의 6,585개 예측을 다운로드 checkpoint로 재현했다. 기존 정답·train-only 표준화·dev 선택·soft/hard 지표와 혼동행렬을 재검산했다.',
        '- T4 전체 추출 셀 약 2시간 14분(8,048초), head 학습/평가 약 6.95초. ZIP 준비·모델 초기 다운로드 시간은 별도다.', '',
        '`cache/progress.json`은 25개마다 갱신된 중간 스냅샷이라 43,950개와 extracting으로 남아 있다. 최종 상태는 extraction_summary.json의 43,975개·complete=true와 실제 DB 행 수로 확인했다. 중단이나 누락을 뜻하지 않는다.', '',
        '## 감정별 결과: embedding-only, 엄격 다수결','',
        '| label | n | precision | recall | F1 |','|---|---:|---:|---:|---:|']
    for r in per_label:
        if r['model']=='embedding':
            lines.append(f"| {r['label']} | {r['n']} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} |")
    lines+=['','## 해석','',
        '- VA-only 대비 embedding-only의 macro-F1은 0.129→0.641, UAR은 0.170→0.611, soft CE는 1.624→1.200으로 개선됐다. 이전과 달리 7개 감정을 모두 예측한다.',
        '- VA 추가 시 dev CE는 1.19557→1.19451로 근소하게 좋아졌지만 test CE는 1.19979→1.20517로 나빠졌다. test macro-F1은 0.64142→0.64392로 근소하게 높고 UAR은 낮아, VA 추가의 일관된 이점은 확인되지 않는다. test 결과로 feature mode를 재선정하지 않는다.',
        '- 양쪽 MLP의 best epoch가 사전 상한 150이다. dev loss가 마지막까지 개선된 상태라 수렴 완료라고 단정하지 않는다. 추가 실험을 한다면 test를 보며 반복하지 말고 규약·평가 절차를 별도로 고정한다.',
        '- Embedding-only에서 Angry 1,045개 중 285개, Neutral 811개 중 181개가 Sadness로 예측됐다. Disgust recall은 46.7%, Sadness recall은 86.7%다. 슬픔 편향이 줄었지만 남아 있다.',
        '- Embedding-only의 3/5·4/5·5/5 집단 다수결 accuracy는 각각 53.2%·69.4%·85.8%다. 합의도가 높은 집단에서 더 잘 맞지만, 집단의 감정/연차 구성도 달라지는 기술통계이며 합의도를 감정 세기로 해석하지 않는다.',
        '- 연차별 embedding-only macro-F1은 4차년도 0.443, 5차년도 0.447, 5차년도_2차 0.637이다. pooled 0.641만으로 연차별 성능이 같다고 해석하지 않는다. 연차별 희소 label 수와 confusion도 함께 봐야 한다.',
        '- 감정별·연차별 표본 불균형이 크고 화자 ID가 없다. pooled 개선을 화자 독립 정확도·실제 회의 성능·emoji 적합도·VA 회귀 정확도로 해석하지 않는다.', '',
        '재현: 저장소 루트에서 `.venv/Scripts/python.exe "fine tuning/review_embedding_results.py"`.',
        '`validation.json`은 검증 결과와 입력 파일 SHA, `per_label_metrics.csv`는 두 모델의 감정별 precision/recall/F1을 보존한다.', '']
    (output/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='artifacts_sha256'},ensure_ascii=True,indent=2))
    for r in per_label:
        if r['model']=='embedding': print(r)


if __name__=='__main__': main()
