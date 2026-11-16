"""Frozen audEERING inference only, one VA prediction per recording, resumable."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import sqlite3
import time
from annotations import load_annotations,write_analysis

MODEL='audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim'


def load_model(directory,device):
    import torch
    from torch import nn
    from transformers import AutoFeatureExtractor
    from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model,Wav2Vec2PreTrainedModel

    class RegressionHead(nn.Module):
        def __init__(self,config):
            super().__init__()
            self.dense=nn.Linear(config.hidden_size,config.hidden_size)
            self.dropout=nn.Dropout(config.final_dropout)
            self.out_proj=nn.Linear(config.hidden_size,config.num_labels)
        def forward(self,x):
            return self.out_proj(self.dropout(torch.tanh(self.dense(self.dropout(x)))))

    class EmotionModel(Wav2Vec2PreTrainedModel):
        def __init__(self,config):
            super().__init__(config)
            self.wav2vec2=Wav2Vec2Model(config)
            self.classifier=RegressionHead(config)
            self.init_weights()
        def forward(self,values):
            hidden=self.wav2vec2(values).last_hidden_state.mean(dim=1)
            return self.classifier(hidden)

    model,info=EmotionModel.from_pretrained(directory,local_files_only=True,
        output_loading_info=True,attn_implementation='eager')
    if any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
        raise ValueError('Checkpoint did not load strictly: '+str(info))
    if model.config.num_labels!=3:
        raise ValueError('Expected official arousal/dominance/valence regression head')
    processor=AutoFeatureExtractor.from_pretrained(directory,local_files_only=True)
    if processor.sampling_rate!=16000: raise ValueError('Unexpected model sample rate')
    return model.to(device).eval(),processor


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--require-g4',action='store_true')
    parser.add_argument('--revision',help='Pinned Hub revision; first run resolves and records it')
    args=parser.parse_args()
    import torch
    if not torch.cuda.is_available(): raise RuntimeError('CUDA GPU required; no CPU fallback')
    gpu=torch.cuda.get_device_name(0)
    if args.require_g4 and not ('RTX PRO 6000' in gpu and 'Blackwell' in gpu):
        raise RuntimeError('Expected previously observed Colab G4 hardware, got '+gpu)
    args.output.mkdir(parents=True,exist_ok=True)
    records,source=load_annotations(args.dataset)
    from huggingface_hub import HfApi,snapshot_download
    manifest_path=args.output/'extraction_manifest.json'
    existing=json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    revision=args.revision or (existing['model_revision'] if existing else HfApi().model_info(MODEL).sha)
    identity=dict(model_id=MODEL,model_revision=revision,csv_sha256=source['csv_sha256'],
        sample_rate=16000,processing='mono mean; scipy resample_poly; official feature extractor normalization; full recording; float32 eager inference',
        output_order=['arousal','dominance','valence'])
    if existing and any(existing.get(k)!=v for k,v in identity.items()):
        raise ValueError('Resume identity mismatch; choose a separate output directory')
    manifest=dict(**identity,gpu=gpu,torch=torch.__version__,training=False,
        weights_fine_tuned=False,model_license='CC-BY-NC-SA-4.0',model_language='English MSP-Podcast',
        expected_annotation_rows=len(records),all_votes_preserved=True)
    manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    snapshot=snapshot_download(MODEL,revision=revision,
        allow_patterns=['config.json','model.safetensors','preprocessor_config.json'])
    if not (Path(snapshot)/'model.safetensors').exists():
        raise ValueError('Expected safetensors checkpoint; no untrusted model code or pickle fallback')
    model,processor=load_model(snapshot,'cuda')
    manifest['observed_model_device']=str(next(model.parameters()).device)
    manifest['transformers_version']=__import__('transformers').__version__
    manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    database=sqlite3.connect(args.output/'va_cache.sqlite')
    database.execute('CREATE TABLE IF NOT EXISTS predictions (wav_id TEXT PRIMARY KEY, payload TEXT NOT NULL)')
    for index,record in enumerate(records):
        previous=database.execute('SELECT payload FROM predictions WHERE wav_id=?',(record['wav_id'],)).fetchone()
        result=dict(wav_id=record['wav_id'],status='missing_audio',valence=None,arousal=None,dominance=None)
        if record['audio_available']:
            path=(args.dataset/record['audio_path']).resolve()
            if not path.is_relative_to(args.dataset.resolve()): raise ValueError('Audio escaped dataset root')
            try:
                raw=path.read_bytes(); digest=hashlib.sha256(raw).hexdigest()
                if previous:
                    cached=json.loads(previous[0])
                    if cached.get('status')=='ok' and cached.get('audio_sha256')==digest: continue
                audio,rate=sf.read(io.BytesIO(raw),dtype='float32',always_2d=True)
                audio=audio.mean(axis=1)
                result.update(audio_sha256=digest,source_rate=rate,duration_seconds=len(audio)/rate)
                if not len(audio) or not np.all(np.isfinite(audio)) or not np.any(audio):
                    raise ValueError('Empty, nonfinite or exactly silent recording')
                divisor=math.gcd(rate,16000)
                if rate!=16000: audio=resample_poly(audio,16000//divisor,rate//divisor).astype('float32')
                values=processor(audio,sampling_rate=16000,return_tensors='pt').input_values.to('cuda')
                torch.cuda.synchronize(); began=time.perf_counter()
                with torch.inference_mode(): scores=model(values)[0].float().cpu().tolist()
                if len(scores)!=3 or not all(math.isfinite(x) for x in scores): raise ValueError('Invalid regression outputs')
                result.update(status='ok',arousal=scores[0],dominance=scores[1],valence=scores[2],
                    inference_ms=(time.perf_counter()-began)*1000,
                    outside_nominal_zero_one=any(x<0 or x>1 for x in scores),audio_truncated=False)
            except Exception as error:
                if isinstance(error,torch.cuda.OutOfMemoryError): torch.cuda.empty_cache()
                result.update(status='error',error=str(error))
        database.execute('INSERT OR REPLACE INTO predictions VALUES (?,?)',
            (record['wav_id'],json.dumps(result,allow_nan=False)))
        database.commit()
        if (index+1)%100==0: print(f'Extracted/checkpointed {index+1}/{len(records)}',flush=True)
    predictions={ident:json.loads(payload) for ident,payload in database.execute('SELECT wav_id,payload FROM predictions')}
    database.close()
    write_analysis(args.dataset,args.output)
    with (args.output/'va_records.jsonl').open('w',encoding='utf-8') as stream:
        for record in records: stream.write(json.dumps({**record,'prediction':predictions[record['wav_id']]},ensure_ascii=False,allow_nan=False)+'\n')
    import csv
    with (args.output/'va_by_annotator.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['wav_id','annotator_slot','emotion','rated_intensity','group','emotion_vote_fraction','status','valence','arousal','dominance'])
        writer.writeheader()
        for record in records:
            prediction=predictions[record['wav_id']]
            for slot,(label,strength) in enumerate(zip(record['votes'],record['intensities']),1):
                writer.writerow(dict(wav_id=record['wav_id'],annotator_slot=slot,emotion=label,rated_intensity=strength,
                    group=record['group'],emotion_vote_fraction=record['vote_fractions'][label],
                    **{k:prediction[k] for k in ('status','valence','arousal','dominance')}))
    from collections import Counter
    report=dict(status_counts=dict(Counter(x['status'] for x in predictions.values())),
        expected_rows=len(records),completed=len(predictions),gpu=gpu,
        accuracy_evaluated=False,thresholds_fitted=False,training=False,
        note='One VA per audio; annotator rows repeat that prediction and are not independent recordings.')
    (args.output/'extraction_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__': main()
