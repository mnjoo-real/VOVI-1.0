"""Frozen audEERING encoder + the genuinely trained seven-emotion soft-label head."""
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
from .emoji_structure import attach_presentation, SER_POLICY

ROOT=Path(__file__).resolve().parents[1]
LABELS=('happiness','angry','disgust','fear','neutral','sadness','surprise')


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''): h.update(block)
    return h.hexdigest()


def ser_decision(scores,config):
    if set(scores)!=set(LABELS): raise ValueError('Expected exact trained seven-label scores')
    values={k:float(v) for k,v in scores.items()}
    if not all(math.isfinite(v) and 0<=v<=1 for v in values.values()) or not math.isclose(sum(values.values()),1.,abs_tol=1e-5):
        raise ValueError('Invalid normalized seven-emotion probabilities')
    ranked=sorted(values,key=values.get,reverse=True)
    label=ranked[0]; confidence=values[label]; margin=confidence-values[ranked[1]]
    accepted=confidence>=config.minimum_confidence and margin>=config.minimum_margin
    return attach_presentation(dict(status='accepted' if accepted else 'uncertain',
        label=label if accepted else None,candidate_label=label,scores=values,confidence=confidence,margin=margin,
        label_space=SER_POLICY['label_space'],mapping_version=SER_POLICY['version'],
        confidence_semantics='uncalibrated softmax trained on five-rater categorical distributions; not intensity',
        human_suitability_validated=False))


class EmbeddingSER:
    def __init__(self,config):
        self.config=config
        settings=json.loads((ROOT/'config/embedding-ser.json').read_text(encoding='utf-8'))
        identity=json.loads((ROOT/settings['identity_path']).read_text(encoding='utf-8'))
        directory=ROOT/settings['encoder_dir']; headpath=ROOT/settings['head_path']
        for name,expected in identity['model_files_sha256'].items():
            if file_hash(directory/name)!=expected: raise ValueError('Frozen encoder file SHA mismatch: '+name)
        import torch
        from torch import nn
        from transformers import AutoFeatureExtractor
        from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model,Wav2Vec2PreTrainedModel
        self.torch=torch; torch.set_num_threads(4)
        self.device=('cuda' if torch.cuda.is_available() else 'cpu') if config.device=='auto' else config.device
        class RegressionHead(nn.Module):
            def __init__(self,cfg):
                super().__init__(); self.dense=nn.Linear(cfg.hidden_size,cfg.hidden_size)
                self.dropout=nn.Dropout(cfg.final_dropout); self.out_proj=nn.Linear(cfg.hidden_size,cfg.num_labels)
            def forward(self,x):
                return self.out_proj(self.dropout(torch.tanh(self.dense(self.dropout(x)))))
        class FrozenVA(Wav2Vec2PreTrainedModel):
            def __init__(self,cfg):
                super().__init__(cfg); self.wav2vec2=Wav2Vec2Model(cfg); self.classifier=RegressionHead(cfg); self.init_weights()
        self.model,info=FrozenVA.from_pretrained(directory,local_files_only=True,output_loading_info=True,attn_implementation='eager')
        if any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
            raise ValueError('Frozen encoder checkpoint did not load strictly: '+str(info))
        self.processor=AutoFeatureExtractor.from_pretrained(directory,local_files_only=True)
        if self.processor.sampling_rate!=16000: raise ValueError('Expected official 16kHz processor')
        ck=torch.load(headpath,map_location='cpu',weights_only=True)
        if (ck['feature_mode']!='embedding' or ck['width']!=1024 or ck['kind']!='mlp64'
            or tuple(ck['labels'])!=LABELS or ck['embedding_revision']!=identity['revision']
            or ck['split_manifest_sha256']!=identity['split_manifest_sha256']):
            raise ValueError('Trained head identity/labels/feature contract mismatch')
        self.head=nn.Sequential(nn.Linear(1024,64),nn.Tanh(),nn.Linear(64,7))
        self.head.load_state_dict(ck['state_dict'],strict=True)
        self.mean=ck['mean'].to(self.device); self.scale=ck['scale'].to(self.device)
        if self.mean.shape!=(1024,) or self.scale.shape!=(1024,) or not torch.isfinite(self.mean).all() or not torch.isfinite(self.scale).all() or (self.scale<=0).any():
            raise ValueError('Invalid train-only scaler')
        self.model.to(self.device).eval().requires_grad_(False)
        self.encoder=self.model.wav2vec2
        self.head.to(self.device).eval().requires_grad_(False)
        self.metadata=dict(provider='vovi_frozen_encoder_trained_softlabel_head',modality='audio',device=self.device,
            labels=list(LABELS),encoder_revision=identity['revision'],encoder_fine_tuned=False,
            trained_head=str(headpath.relative_to(ROOT)),head_sha256=file_hash(headpath),
            training_split_sha256=identity['split_manifest_sha256'],pooling=identity['pooling'],
            selection_reason=settings['selection_reason'],head_kind='1024→64 Tanh→7; train-only standardization',
            text_used_for_emotion=False,thresholds=dict(confidence=config.minimum_confidence,margin=config.minimum_margin,
                calibrated=False),emoji_policy=SER_POLICY,raw_va_used_for_emoji_classification=False,
            human_evaluation_status='deferred_future_work',emotion_ground_truth_for_recording=False)

    def analyze(self,samples,text=''):
        start=time.perf_counter(); samples=np.asarray(samples,dtype=np.float32)
        if samples.ndim!=1 or not np.isfinite(samples).all(): raise ValueError('Expected finite 16kHz mono PCM')
        duration=len(samples)/16000
        reason=('utterance_too_short' if duration<self.config.minimum_seconds else
                'utterance_too_long_for_full_recording_ser' if duration>self.config.maximum_seconds else
                'silence' if float(np.sqrt(np.mean(samples.astype(np.float64)**2)))<=self.config.minimum_rms else None)
        if reason: return dict(status='unavailable',label=None,emoji=None,reason=reason,provider=self.metadata['provider'])
        torch=self.torch
        def checkpoint():
            if self.config.profile_stages and self.device.startswith('cuda'): torch.cuda.synchronize()
            return time.perf_counter()
        before=checkpoint()
        with torch.inference_mode():
            values=self.processor(samples,sampling_rate=16000,return_tensors='pt').input_values.to(self.device)
            embedding=self.encoder(values).last_hidden_state.mean(dim=1)
            encoded=checkpoint()
            logits=self.head((embedding-self.mean)/self.scale)
            probs=torch.softmax(logits.float(),dim=1)[0].cpu().tolist()
            raw=self.model.classifier(embedding)[0].float().cpu().tolist()
            finished=checkpoint()
        result=ser_decision(dict(zip(LABELS,probs)),self.config)
        result.update(provider=self.metadata['provider'],modality='audio',processing_ms=(time.perf_counter()-start)*1000,
            audio_truncated=False,text_used=False,raw_va=dict(valence=raw[2],arousal=raw[0],dominance=raw[1],
                coordinate_space='audeering_raw_unmodified_not_survey_va'))
        if self.config.profile_stages: result['stage_metrics']=dict(ser_ms=(encoded-before)*1000,ser_head_ms=(finished-encoded)*1000)
        return result
