"""Resumable 1024-D mean-pooled encoder embeddings from the pinned VA model."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import sqlite3
import time

import numpy as np

REVISION = '6eba34a2485ea31cb03600241787c3a5edab8626'
DIM = 1024
ROOT = Path(__file__).resolve().parent


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def read_manifest(path):
    rows=[json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines()]
    keys=[(r['dataset'],r['wav_id']) for r in rows]
    if len(set(keys))!=len(keys) or len({r['audio_sha256'] for r in rows})!=len(rows):
        raise ValueError('Duplicate recording or audio SHA in fixed split')
    if any(r['split'] not in ('train','dev','test') for r in rows):
        raise ValueError('Invalid fixed split')
    return rows


def connect_cache(output, identity):
    output.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(output/'embeddings.sqlite')
    db.execute('PRAGMA journal_mode=DELETE')
    db.execute('CREATE TABLE IF NOT EXISTS identity (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
    text=json.dumps(identity,sort_keys=True)
    existing=db.execute("SELECT value FROM identity WHERE key='identity'").fetchone()
    if existing and existing[0]!=text:
        db.close()
        raise ValueError('Embedding cache identity mismatch; choose a separate output folder')
    db.execute("INSERT OR IGNORE INTO identity VALUES ('identity',?)",(text,))
    db.execute('''CREATE TABLE IF NOT EXISTS embeddings (
        dataset TEXT NOT NULL, wav_id TEXT NOT NULL, audio_sha256 TEXT NOT NULL,
        vector BLOB NOT NULL, duration_seconds REAL NOT NULL,
        inference_seconds REAL NOT NULL, va_max_abs_delta REAL NOT NULL,
        PRIMARY KEY(dataset,wav_id))''')
    db.execute('''CREATE TABLE IF NOT EXISTS errors (
        dataset TEXT NOT NULL,wav_id TEXT NOT NULL,message TEXT NOT NULL,
        PRIMARY KEY(dataset,wav_id))''')
    db.commit()
    return db


def index_audio(root, years):
    inventory={}
    for year in sorted(set(years)):
        directory=Path(root)/year
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        for path in directory.rglob('*'):
            if not path.is_file() or path.suffix.lower()!='.wav':
                continue
            key=(year,path.stem)
            if key in inventory:
                raise ValueError(f'Duplicate WAV ID in {year}: {path.stem}')
            inventory[key]=path
    return inventory


def pilot_rows(rows):
    """Five fixed train-only recordings per year; not an evaluation dataset."""
    selected=[]
    for year in sorted({r['dataset'] for r in rows}):
        pool=sorted((r for r in rows if r['dataset']==year and r['split']=='train'),
                    key=lambda r:hashlib.sha256(('embedding-pilot:'+r['audio_sha256']).encode()).hexdigest())
        selected.extend(pool[:5])
    return selected


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split-manifest',type=Path,required=True)
    parser.add_argument('--dataset-root',type=Path,required=True)
    parser.add_argument('--model-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--threads',type=int,default=12)
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    import torch
    import soundfile as sf
    from scipy.signal import resample_poly
    from extract_va import load_model
    torch.set_num_threads(args.threads); torch.set_num_interop_threads(1)
    if args.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA explicitly required; no silent CPU fallback')
    rows=read_manifest(args.split_manifest)
    subset=pilot_rows(rows) if args.pilot else rows
    identity=dict(split_manifest_sha256=digest(args.split_manifest),
        model_id='audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim',revision=REVISION,
        model_files_sha256={name:digest(args.model_dir/name) for name in
                            ['model.safetensors','config.json','preprocessor_config.json']},
        pooling='last_hidden_state.mean(dim=1), full recording, no padding',
        dimension=DIM,dtype='float32',sample_rate=16000,
        processing='mono mean; scipy resample_poly; official feature extractor normalization; eager attention',
        va_consistency_max_abs_tolerance=.005)
    db=connect_cache(args.output,identity)
    save(args.output/'identity.json',identity)
    inventory=index_audio(args.dataset_root,[r['dataset'] for r in subset])
    missing=[(r['dataset'],r['wav_id']) for r in subset if (r['dataset'],r['wav_id']) not in inventory]
    if missing:
        raise FileNotFoundError(f'{len(missing)} fixed-manifest WAVs missing; first: {missing[:3]}')
    pending=[]
    for r in subset:
        cached=db.execute('SELECT audio_sha256,length(vector) FROM embeddings WHERE dataset=? AND wav_id=?',
                          (r['dataset'],r['wav_id'])).fetchone()
        if cached:
            if cached!=(r['audio_sha256'],DIM*4):
                raise ValueError('Cached record identity or vector size mismatch')
            if digest(inventory[(r['dataset'],r['wav_id'])])!=r['audio_sha256']:
                raise ValueError('Cached WAV content changed from fixed split')
        else:
            pending.append(r)
    print(f'Fixed manifest={len(rows)}; requested={len(subset)}; pending={len(pending)}; device={args.device}',flush=True)
    if pending:
        print('Loading pinned local model ...',flush=True)
        model,processor=load_model(args.model_dir,args.device)
        if model.config.hidden_size!=DIM:
            raise ValueError('Unexpected hidden dimension')
        model.requires_grad_(False)
    began=time.perf_counter(); errors=[]; new_count=0
    for i,r in enumerate(pending,1):
        key=(r['dataset'],r['wav_id'])
        try:
            start=time.perf_counter()
            raw=inventory[key].read_bytes()
            if hashlib.sha256(raw).hexdigest()!=r['audio_sha256']:
                raise ValueError('WAV SHA differs from fixed split manifest')
            audio,rate=sf.read(io.BytesIO(raw),dtype='float32',always_2d=True)
            audio=audio.mean(axis=1)
            if not len(audio) or not np.isfinite(audio).all() or not np.any(audio):
                raise ValueError('Empty, nonfinite or silent audio')
            duration=len(audio)/rate; factor=math.gcd(rate,16000)
            if rate!=16000:
                audio=resample_poly(audio,16000//factor,rate//factor).astype('float32')
            values=processor(audio,sampling_rate=16000,return_tensors='pt').input_values.to(args.device)
            if args.device=='cuda': torch.cuda.synchronize()
            infer_start=time.perf_counter()
            with torch.inference_mode():
                vector=model.wav2vec2(values).last_hidden_state.mean(dim=1)
                scores=model.classifier(vector)[0].float().cpu().numpy()
                embedding=vector[0].float().cpu().numpy()
            if args.device=='cuda': torch.cuda.synchronize()
            elapsed=time.perf_counter()-infer_start
            if embedding.shape!=(DIM,) or not np.isfinite(embedding).all():
                raise ValueError('Invalid embedding')
            delta=float(np.max(np.abs(scores[[2,0]]-r['features'])))
            if not math.isfinite(delta) or delta>.005:
                raise ValueError(f'Recomputed VA differs from original export by {delta}; audit preprocessing/model')
            db.execute('INSERT INTO embeddings VALUES (?,?,?,?,?,?,?)',
                       (*key,r['audio_sha256'],embedding.astype('<f4').tobytes(),duration,elapsed,delta))
            db.execute('DELETE FROM errors WHERE dataset=? AND wav_id=?',key)
            db.commit(); new_count+=1
            print(f'[{i}/{len(pending)}] {r["dataset"]}/{r["wav_id"]}: {duration:.2f}s audio, {elapsed:.3f}s inference, VA delta={delta:.2g}',flush=True)
        except Exception as error:
            db.execute('INSERT OR REPLACE INTO errors VALUES (?,?,?)',(*key,str(error))); db.commit()
            errors.append(dict(dataset=key[0],wav_id=key[1],error=str(error)))
            print('ERROR: '+str(error),flush=True)
            if args.device=='cuda': torch.cuda.empty_cache()
        if i%25==0:
            save(args.output/'progress.json',dict(requested=len(subset),processed_this_run=i,new_ok=new_count,
                elapsed_seconds=time.perf_counter()-began,errors=len(errors),stage='extracting'))
    keys={(r['dataset'],r['wav_id']) for r in rows}
    cached=db.execute('SELECT dataset,wav_id,duration_seconds,inference_seconds,va_max_abs_delta FROM embeddings').fetchall()
    relevant=[r for r in cached if (r[0],r[1]) in keys]
    report=dict(stage='pilot' if args.pilot else 'full',manifest_records=len(rows),cached_records=len(relevant),
        complete=len(relevant)==len(rows),new_records=new_count,errors=errors,
        device=args.device,torch=torch.__version__,threads=args.threads,
        gpu=torch.cuda.get_device_name(0) if args.device=='cuda' else None,
        wall_seconds=time.perf_counter()-began,
        vector_bytes_per_record=DIM*4,full_vector_payload_bytes=len(rows)*DIM*4,
        max_va_abs_delta=max((r[4] for r in relevant),default=None),
        all_full_recording=True,encoder_fine_tuned=False,
        estimated_full_inference_hours=(float(np.mean([r[3] for r in relevant]))*len(rows)/3600) if args.pilot and relevant else None,
        estimate_note='Pilot is 15 fixed train-only random recordings, not duration stratified; estimate is approximate and excludes startup/I/O/cache overhead.')
    save(args.output/('pilot_summary.json' if args.pilot else 'extraction_summary.json'),report)
    print(json.dumps(report,ensure_ascii=True,indent=2),flush=True)
    db.close()
    if errors:
        raise RuntimeError(f'{len(errors)} extraction errors; cached successes preserved; rerun retries failures')


if __name__=='__main__':
    main()
