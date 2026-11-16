"""Batch-one CPU latency of all 18 heads and real audio-to-decision SER paths."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import math
import os
import platform
import random
import time
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from ser_model_catalog import ROOT,LABELS,catalog
from extract_frozen_embeddings import digest
from extract_va import load_model
from build_ser_comparison_report import write_csv

OUTPUT=ROOT/'results/ser-latency-2026-10-21'


def save(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')


def summarize(values):
    return dict(n=len(values),median_ms=float(np.median(values)),mean_ms=float(np.mean(values)),
                p95_ms=float(np.quantile(values,.95)),min_ms=float(np.min(values)),max_ms=float(np.max(values)))


def decision(head,features,mean,scale,temperature=None,policy=None):
    logits=head((features-mean)/scale)
    if temperature is not None:logits=logits/temperature
    probabilities=torch.softmax(logits,dim=1)[0]
    scores=probabilities.tolist()
    if policy is None:accepted=True
    elif policy.get('force_abstain'):accepted=False
    else:
        ordered=probabilities.topk(2).values
        accepted=bool((ordered[0]>=policy['confidence']) & ((ordered[0]-ordered[1])>=policy['margin']))
    return scores,accepted


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--head-repeats',type=int,default=300)
    parser.add_argument('--audio-repeats',type=int,default=5)
    args=parser.parse_args()
    if args.head_repeats<30 or args.audio_repeats<3:raise ValueError('Insufficient timing repetitions')
    OUTPUT.mkdir(exist_ok=False)
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(20261021)
    entries=catalog()
    parameters=json.loads((ROOT/'results/ser-calibration-abstention-2026-10-21/parameters_before_test.json').read_text(encoding='utf8'))
    fixed=dict(confidence=.65,margin=.15,force_abstain=False)
    # Real cached dev features are outside the timed block (head-only benchmark).
    manifest=ROOT/'results/embedding-7emotion-2026-10-15/baseline_split_manifest.jsonl'
    records=[json.loads(s) for s in manifest.read_text(encoding='utf8').splitlines()]
    dev=[r for r in records if r['split']=='dev'][:32]
    import sqlite3
    vectors=[]
    with sqlite3.connect(f'{(ROOT/"results/embedding-7emotion-2026-10-15/cache/embeddings.sqlite").resolve().as_uri()}?mode=ro',uri=True) as db:
        for r in dev:
            sha,blob=db.execute('SELECT audio_sha256,vector FROM embeddings WHERE dataset=? AND wav_id=?',(r['dataset'],r['wav_id'])).fetchone()
            assert sha==r['audio_sha256']
            vectors.append(np.frombuffer(blob,dtype='<f4').copy())
    embedding=torch.tensor(np.stack(vectors));va=torch.tensor(np.array([r['features'] for r in dev],np.float32))
    heads={};head_load=[]
    print('Loading eighteen local heads.',flush=True)
    for e in entries:
        began=time.perf_counter_ns()
        ck=torch.load(e['checkpoint'],map_location='cpu',weights_only=True)
        width={'VA-only':2,'Embedding':1024,'VA+Embedding':1026}[e['mode']];hidden=16 if width==2 else 64
        head=torch.nn.Sequential(torch.nn.Linear(width,hidden),torch.nn.Tanh(),torch.nn.Linear(hidden,7))
        head.load_state_dict(ck['state_dict']);head.eval().requires_grad_(False)
        if 'mean' in ck:mean,scale=ck['mean'],ck['scale']
        else:
            p=json.loads((ROOT/'results/soft-label-va-2026-10-15/protocol.json').read_text(encoding='utf8'))['standardization']
            mean=torch.tensor(p['mean'],dtype=torch.float32);scale=torch.tensor(p['scale'],dtype=torch.float32)
        assert list(ck['labels'])==LABELS and mean.shape==scale.shape==(width,) and (scale>0).all()
        heads[e['id']]=(head,mean,scale)
        head_load.append(dict(model=e['id'],load_ms=(time.perf_counter_ns()-began)/1e6,parameters=sum(p.numel() for p in head.parameters())))
    head_measurements=[]
    with torch.inference_mode():
        for e in entries:
            head,mean,scale=heads[e['id']]
            x=va if e['mode']=='VA-only' else embedding if e['mode']=='Embedding' else torch.cat([embedding,va],1)
            t=parameters[e['id']]['temperature'];policy=parameters[e['id']]['policy']
            for _ in range(30):decision(head,x[:1],mean,scale,t,fixed)
            for stage,temp,rule in [('raw',None,None),('calibrated_fixed',t,fixed),('calibrated_dev_policy',t,policy)]:
                for i in range(args.head_repeats):
                    features=x[i%len(x):i%len(x)+1]
                    began=time.perf_counter_ns();scores,accepted=decision(head,features,mean,scale,temp,rule)
                    elapsed=(time.perf_counter_ns()-began)/1e6
                    head_measurements.append(dict(model=e['id'],stage=stage,repetition=i,ms=elapsed))
                assert np.isfinite(scores).all() and abs(sum(scores)-1)<1e-5
    write_csv(OUTPUT/'head_measurements.csv',head_measurements)
    print('Head-only timing complete; loading shared frozen encoder.',flush=True)
    directory=ROOT/'results/cpu-pilot/model'
    identity=json.loads((ROOT/'results/embedding-7emotion-2026-10-15/cache/identity.json').read_text(encoding='utf8'))
    for name,sha in identity['model_files_sha256'].items():assert digest(directory/name)==sha
    began=time.perf_counter_ns();encoder,processor=load_model(directory,'cpu')
    encoder_load_ms=(time.perf_counter_ns()-began)/1e6
    encoder.requires_grad_(False)
    audio_path=ROOT.parent/'data/audio/korean_sample.wav'
    audio,rate=sf.read(audio_path,dtype='float32',always_2d=True);audio=audio.mean(1)
    if rate!=16000:
        divisor=math.gcd(rate,16000);audio=resample_poly(audio,16000//divisor,rate//divisor).astype(np.float32)
    clips={seconds:audio[32000:32000+int(seconds*16000)].copy() for seconds in [1.,3.,5.]}
    assert all(len(x)==int(seconds*16000) and np.isfinite(x).all() for seconds,x in clips.items())
    measurements=[]
    def run(e,seconds):
        head,mean,scale=heads[e['id']];start=time.perf_counter_ns()
        values=processor(clips[seconds],sampling_rate=16000,return_tensors='pt').input_values
        processed=time.perf_counter_ns()
        features=encoder.wav2vec2(values).last_hidden_state.mean(1)
        encoded=time.perf_counter_ns()
        if e['mode']!='Embedding':
            raw=encoder.classifier(features)
            va_values=raw[:,[2,0]] # Official output A,D,V -> feature order V,A.
            features=va_values if e['mode']=='VA-only' else torch.cat([features,va_values],1)
        extracted=time.perf_counter_ns()
        scores,accepted=decision(head,features,mean,scale,parameters[e['id']]['temperature'],fixed)
        finish=time.perf_counter_ns()
        assert np.isfinite(scores).all() and abs(sum(scores)-1)<1e-5
        return dict(preprocess_ms=(processed-start)/1e6,encoder_ms=(encoded-processed)/1e6,
            va_projection_ms=(extracted-encoded)/1e6,head_post_ms=(finish-extracted)/1e6,total_ms=(finish-start)/1e6,
            rtf=(finish-start)/1e9/seconds,accepted=accepted)
    rng=random.Random(20261021)
    with torch.inference_mode():
        for seconds in clips:run(entries[1],seconds) # Shape-specific warm-up, not measured.
        for repetition in range(args.audio_repeats):
            cases=[(e,seconds) for e in entries for seconds in clips];rng.shuffle(cases)
            for e,seconds in cases:
                result=run(e,seconds)
                row=dict(model=e['id'],duration_seconds=seconds,repetition=repetition,**result)
                measurements.append(row)
            write_csv(OUTPUT/'audio_measurements.csv',measurements)
            print(f'Audio repeat {repetition+1}/{args.audio_repeats}: {len(measurements)} real SER calls timed.',flush=True)
    head_stats=[];audio_stats=[]
    for e in entries:
        for stage in ['raw','calibrated_fixed','calibrated_dev_policy']:
            head_stats.append(dict(model=e['id'],dataset=e['dataset'],mode=e['mode'],stage=stage,
                **summarize([r['ms'] for r in head_measurements if r['model']==e['id'] and r['stage']==stage])))
        for seconds in clips:
            subset=[r for r in measurements if r['model']==e['id'] and r['duration_seconds']==seconds]
            audio_stats.append(dict(model=e['id'],dataset=e['dataset'],mode=e['mode'],duration_seconds=seconds,
                **summarize([r['total_ms'] for r in subset]),median_encoder_ms=float(np.median([r['encoder_ms'] for r in subset])),
                median_head_post_ms=float(np.median([r['head_post_ms'] for r in subset])),median_rtf=float(np.median([r['rtf'] for r in subset]))))
    write_csv(OUTPUT/'head_summary.csv',head_stats);write_csv(OUTPUT/'audio_summary.csv',audio_stats)
    write_csv(OUTPUT/'head_load.csv',head_load)
    metadata=dict(measured_at_utc=datetime.now(timezone.utc).isoformat(),cpu=platform.processor(),
        processor_identifier=os.environ.get('PROCESSOR_IDENTIFIER'),logical_cpus=os.cpu_count(),
        torch=torch.__version__,python=platform.python_version(),transformers=__import__('transformers').__version__,
        device='cpu',dtype='float32',batch_size=1,threads=4,interop_threads=1,
        cuda_available=torch.cuda.is_available(),encoder_load_ms=encoder_load_ms,
        head_warmups=30,head_repeats=args.head_repeats,audio_shape_warmups=1,audio_repeats=args.audio_repeats,
        audio=str(audio_path),audio_sha256=digest(audio_path),clip_start_seconds=2.,clip_durations=list(clips),
        audio_protocol='Same real Korean recording, start at 2s; mono/resample outside timing. Feature extractor + shared encoder + optional VA projection + train scaler + head + temperature + fixed confidence/margin rule + scores list conversion timed.',
        head_protocol='Cached real dev features already CPU tensors; train scaler + head + softmax/list; calibrated stages additionally temperature and decision. Batch1; feature slicing and file I/O excluded.',
        limitations=['Local warmed CPU microbenchmark, not a GPU/Colab or production live latency measurement.',
            'Only one recording and three cropped durations, not dataset-wide average or speaker coverage.',
            'Audio n=5 by default: median/min/max descriptive; P95 stored but too few repetitions for stable tail inference.',
            'Disk decode/resample, model load, audio collection/VAD, STT/alignment, network, rendering and queuing excluded from warmed SER times.',
            'Models with equal architectures have equal compute structure; small differences may be timing noise.',
            'No CPU affinity or external-system-load control; random case order across repeats reduces order effects.',
            'VA-only requires the same encoder to extract VA; VA+Embedding shares one encoder pass, never two.'])
    save(OUTPUT/'metadata.json',metadata)
    save(OUTPUT/'summary.json',dict(metadata=metadata,heads=head_stats,audio=audio_stats,
        sources={e['id']:digest(e['checkpoint']) for e in entries}))
    print('Completed 18-model latency benchmark.',flush=True)


if __name__=='__main__':main()
