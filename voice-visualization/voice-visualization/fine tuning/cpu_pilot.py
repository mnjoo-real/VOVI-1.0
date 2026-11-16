"""Measure frozen full-recording CPU VA inference on duration-stratified samples."""
import argparse
from collections import defaultdict
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import sys
import time
import wave

from annotations import load_annotations
from extract_va import MODEL, load_model


def save(path, data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path(__file__).parent/'results/cpu-pilot')
    parser.add_argument('--prepare-model',action='store_true')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    model_info_path=args.output/'model_snapshot.json'
    if args.prepare_model:
        from huggingface_hub import HfApi,snapshot_download
        revision=HfApi().model_info(MODEL).sha
        snapshot=snapshot_download(MODEL,revision=revision,
            local_dir=str(args.output/'model'),
            allow_patterns=['config.json','model.safetensors','preprocessor_config.json'])
        save(model_info_path,dict(model_id=MODEL,revision=revision,snapshot=snapshot))
        print('Model prepared: '+revision,flush=True)
        return
    model_info=json.loads(model_info_path.read_text(encoding='utf-8'))
    print('Loading numerical libraries',flush=True)
    import numpy as np
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    print('Numerical libraries loaded; scanning annotations',flush=True)
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    rng=random.Random(20261015)
    strata=[]
    selected=[]
    inventory=[]
    missing=0
    for source in sorted(args.dataset.glob('*.csv')):
        print('Reading '+source.name,flush=True)
        records,metadata=load_annotations(args.dataset,source.name)
        available=[]
        for record in records:
            if not record['audio_available']:
                missing+=1
                continue
            with wave.open(str(args.dataset/record['audio_path']),'rb') as wav:
                duration=wav.getnframes()/wav.getframerate()
            available.append(dict(dataset=source.stem,wav_id=record['wav_id'],
                                  audio_path=record['audio_path'],duration_seconds=duration))
        available.sort(key=lambda r:(r['duration_seconds'],r['wav_id']))
        inventory.append(dict(dataset=source.stem,csv_sha256=metadata['csv_sha256'],
                              csv_rows=len(records),audio_rows=len(available),
                              duration_seconds=sum(r['duration_seconds'] for r in available),
                              min_seconds=available[0]['duration_seconds'],max_seconds=available[-1]['duration_seconds']))
        print(f'{source.name}: {len(available)} durations read',flush=True)
        for index in range(5):
            pool=available[len(available)*index//5:len(available)*(index+1)//5]
            key=source.stem+':'+str(index)
            sample=rng.sample(pool,min(4,len(pool)))
            strata.append(dict(key=key,population=len(pool),
                               min_duration=pool[0]['duration_seconds'],max_duration=pool[-1]['duration_seconds']))
            selected.extend(dict(r,stratum=key,diagnostic_only=False) for r in sample)
        longest=available[-1]
        if not any(r['dataset']==longest['dataset'] and r['wav_id']==longest['wav_id'] for r in selected):
            selected.append(dict(longest,stratum=None,diagnostic_only=True))
    save(args.output/'sample_manifest.json',dict(seed=20261015,inventory=inventory,strata=strata,samples=selected))
    print(f'Inventoried {sum(r["audio_rows"] for r in inventory)} audio files; pilot {len(selected)} samples',flush=True)
    start=time.perf_counter()
    model,processor=load_model(model_info['snapshot'],'cpu')
    load_seconds=time.perf_counter()-start
    assert next(model.parameters()).device.type=='cpu'

    def infer(record):
        began=time.perf_counter()
        raw=(args.dataset/record['audio_path']).read_bytes()
        audio,rate=sf.read(io.BytesIO(raw),dtype='float32',always_2d=True)
        audio=audio.mean(axis=1)
        if not len(audio) or not np.isfinite(audio).all() or not np.any(audio):
            raise ValueError('Invalid or silent audio')
        divisor=math.gcd(rate,16000)
        if rate!=16000:
            audio=resample_poly(audio,16000//divisor,rate//divisor).astype('float32')
        values=processor(audio,sampling_rate=16000,return_tensors='pt').input_values
        inference_start=time.perf_counter()
        with torch.inference_mode():
            scores=model(values)[0].float().tolist()
        inference_seconds=time.perf_counter()-inference_start
        if len(scores)!=3 or not all(math.isfinite(s) for s in scores):
            raise ValueError('Invalid VA outputs')
        return dict(**record,status='ok',arousal=scores[0],dominance=scores[1],valence=scores[2],
                    inference_seconds=inference_seconds,total_seconds=time.perf_counter()-began,
                    audio_sha256=hashlib.sha256(raw).hexdigest(),audio_truncated=False)

    representative=sorted(selected,key=lambda r:r['duration_seconds'])[len(selected)//2]
    infer(representative)  # Untimed warm-up; exclude from extrapolation.
    thread_trials={}
    for threads in (4,8,12):
        torch.set_num_threads(threads)
        infer(representative)
        timings=[infer(representative)['total_seconds'] for _ in range(3)]
        thread_trials[str(threads)]=timings
        print(f'Threads {threads}: median {statistics.median(timings):.3f}s',flush=True)
    chosen=int(min(thread_trials,key=lambda k:statistics.median(thread_trials[k])))
    torch.set_num_threads(chosen)
    results=[]
    pilot_start=time.perf_counter()
    with (args.output/'measurements.jsonl').open('w',encoding='utf-8') as stream:
        for index,record in enumerate(selected,1):
            try:
                result=infer(record)
            except Exception as error:
                result=dict(**record,status='error',error=str(error))
            results.append(result)
            stream.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
            print(f'Pilot {index}/{len(selected)}: '+
                  (f"{result['duration_seconds']:.2f}s audio -> {result['total_seconds']:.3f}s CPU" if result['status']=='ok' else result['error']),flush=True)
    grouped=defaultdict(list)
    for r in results:
        if r['status']=='ok' and not r['diagnostic_only']:
            grouped[r['stratum']].append(r['total_seconds'])
    errors=[r for r in results if r['status']!='ok']
    estimates={}
    for item in inventory:
        year_strata=[s for s in strata if s['key'].startswith(item['dataset']+':')]
        estimates[item['dataset']]=sum(s['population']*statistics.mean(grouped[s['key']]) for s in year_strata)
    total=sum(estimates.values())
    boot_rng=np.random.default_rng(20261015)
    boot=np.zeros(2000)
    for s in strata:
        times=grouped[s['key']]
        boot+=s['population']*boot_rng.choice(times,size=(2000,len(times)),replace=True).mean(axis=1)
    report=dict(model=model_info,cpu=platform.processor(),logical_cpus=os.cpu_count(),
        torch=torch.__version__,transformers=__import__('transformers').__version__,
        device='cpu',dtype='float32',batch_size=1,threads=chosen,interop_threads=1,
        thread_trials=thread_trials,model_load_seconds=load_seconds,
        pilot_wall_seconds=time.perf_counter()-pilot_start,sample_count=len(results),errors=errors,
        audio_rows=sum(r['audio_rows'] for r in inventory),missing_audio=missing,
        total_audio_hours=sum(r['duration_seconds'] for r in inventory)/3600,
        per_year_estimated_hours={k:v/3600 for k,v in estimates.items()},
        estimated_total_hours=total/3600,
        sampling_bootstrap_95_percent_hours=(np.quantile(boot,[.025,.975])/3600).tolist(),
        weighted_seconds_per_file=total/sum(r['audio_rows'] for r in inventory),
        weighted_realtime_factor=total/sum(r['duration_seconds'] for r in inventory),
        all_full_recording=True,training=False,thresholds_fitted=False,
        caveats=['Stratified 4 samples per duration quintile per year; additional longest files are diagnostic only.',
                 'Bootstrap range measures sample variability only; sustained thermal throttling, other workloads and storage changes can widen runtime.',
                 'Model download, full-run startup, exports and SQLite checkpoint overhead excluded from projection.'])
    save(args.output/'cpu_pilot_summary.json',report)
    lines=['# 로컬 CPU VA 추출 pilot','',
        f"CPU: Intel Core Ultra 7 155H, 논리 프로세서 {os.cpu_count()}개. 실제 추론: CPU float32, batch 1, threads {chosen}.",
        f"모델 revision: `{model_info['revision']}`. 원본 전체 발화를 16kHz mono로 처리했고 자르지 않았다.",
        f"연도별 길이 5분위마다 4개를 표본 추출하고 각 연도 최장 발화를 추가 점검했다. 표본 {len(results)}개, 오류 {len(errors)}개.",
        '', '| 연도 | 예상 시간 |','| --- | ---: |']
    lines.extend(f'| {k} | {v/3600:.2f}시간 |' for k,v in estimates.items())
    low,high=report['sampling_bootstrap_95_percent_hours']
    lines+=['',f"연결 가능한 {report['audio_rows']:,}개 음성의 전체 추정: **{total/3600:.2f}시간**. 파일당 가중 평균 {report['weighted_seconds_per_file']:.3f}초.",
            f'층화 표본 bootstrap 95% 범위: {low:.2f}–{high:.2f}시간. 이 범위는 표본 변동만 반영하며 실제 완료 시간을 보장하지 않는다.',
            f"전체 음성 길이 {report['total_audio_hours']:.2f}시간, 가중 RTF {report['weighted_realtime_factor']:.3f}.",
            f'모델 초기 로딩 {load_seconds:.2f}초. 다운로드·전체 실행 초기화·결과 export·SQLite 저장 비용은 전체 추정에서 제외했다.',
            '장시간 노트북 발열, 절전 설정, 다른 작업, 저장장치 경합에 따라 더 오래 걸릴 수 있다. 이번 실행은 단회 pilot이며 지속 부하 성능 검증은 아니다.',
            'CPU pilot 결과는 별도 저장했다. 기존 G4 extractor의 GPU 요구 조건이나 live provider는 변경하지 않았다. 전체 CPU 실행에는 별도 device 옵션과 다중 연도 resume 경로가 필요하다.','']
    (args.output/'cpu_pilot_summary.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('estimated_total_hours','sampling_bootstrap_95_percent_hours','weighted_seconds_per_file','errors')},ensure_ascii=True),flush=True)


if __name__=='__main__':
    main()
