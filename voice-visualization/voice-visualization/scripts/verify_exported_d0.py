"""Verify relocated package paths, saved-head parity and one offline audio inference."""
import argparse
import csv
import importlib
import json
from pathlib import Path
import sqlite3
import sys
import time
import numpy as np
import soundfile as sf
import torch

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--bundle',type=Path,required=True)
    args=parser.parse_args();bundle=args.bundle.resolve()
    sys.path.insert(0,str(bundle.parent))
    package=importlib.import_module(bundle.name)
    backend=importlib.import_module(bundle.name+'.backend.embedding_ser')
    assert backend.ROOT==bundle and Path(backend.__file__).resolve().is_relative_to(bundle)
    print('Loading exported encoder and calibrated D0 head (offline CPU).',flush=True)
    start=time.perf_counter();model=package.D0EmbeddingModel(device='cpu',calibrated=True,profile_stages=True)
    load_seconds=time.perf_counter()-start
    base=ROOT/'fine tuning/results/embedding-7emotion-2026-10-15'
    with (base/'heads/embedding_test_predictions.csv').open(encoding='utf-8-sig',newline='') as stream:
        reference=next(csv.DictReader(stream))
    with sqlite3.connect(f'{(base/"cache/embeddings.sqlite").resolve().as_uri()}?mode=ro',uri=True) as db:
        blob=db.execute('SELECT vector FROM embeddings WHERE dataset=? AND wav_id=?',(reference['dataset'],reference['wav_id'])).fetchone()[0]
    embedding=torch.tensor(np.frombuffer(blob,dtype='<f4').copy()[None,:])
    engine=model.engine
    with torch.inference_mode():
        normalized=(embedding-engine.mean)/engine.scale
        raw=torch.softmax(engine.head.base_head(normalized),1)[0].numpy()
        calibrated=torch.softmax(engine.head(normalized),1)[0].numpy()
        expected_calibrated=torch.softmax(engine.head.base_head(normalized)/model.temperature,1)[0].numpy()
    expected=np.array([float(reference['pred_'+l]) for l in backend.LABELS])
    np.testing.assert_allclose(raw,expected,atol=1e-6,rtol=1e-5)
    np.testing.assert_allclose(calibrated,expected_calibrated,atol=1e-7)
    print('Exported raw/calibrated head predictions verified.',flush=True)
    path=ROOT/'data/audio/korean_sample.wav'
    audio,rate=sf.read(path,dtype='float32',always_2d=True);audio=audio.mean(1)
    starts=list(range(0,len(audio)-rate+1,rate))
    start_sample=max(starts,key=lambda start:float(np.mean(audio[start:start+rate].astype(float)**2)))
    result=model.analyze(audio[start_sample:start_sample+rate],rate)
    assert result['status'] in ('accepted','uncertain') and set(result['scores'])==set(backend.LABELS)
    assert abs(sum(result['scores'].values())-1)<1e-5 and result['calibrated']
    assert all(np.isfinite(v) for v in result['scores'].values())
    validation=dict(status='passed',bundle=str(bundle),model_load_seconds=load_seconds,
        runtime_root_is_bundle=True,raw_head_matches_original_predictions=True,
        calibrated_head_matches_temperature_scaling=True,input_audio=str(path),
        clip_start_seconds=start_sample/rate,clip_duration_seconds=1.,result=result,
        evidence='Real offline encoder/head inference and stored prediction parity; not human validation.')
    target=ROOT/'data/validation/d0_embedding_export.json';target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(validation,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps(dict(status='passed',validation=str(target),candidate=result['candidate_label'],inference_ms=result['processing_ms']),ensure_ascii=True),flush=True)


if __name__=='__main__':main()
