"""Utterance-level Korean audio/text fusion and separate emoji presentation.

This is a VoVi extension, not an emotion detector from the Ahn paper. Model
scores are uncalibrated; unavailable and uncertain outputs never acquire an emoji.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import yaml
from backend.emoji_structure import attach_presentation, STRUCTURE, LABEL_MAPPING

ROOT = Path(__file__).resolve().parents[1]
LABELS = ('happy', 'sad', 'angry', 'neutral')


@dataclass(frozen=True)
class EmotionConfig:
    provider: str = 'embedding_ser'
    model_dir: str = 'data/models/korean-emotion-fusion'
    device: str = 'auto'
    minimum_confidence: float = .65
    minimum_margin: float = .15
    minimum_seconds: float = .6
    maximum_seconds: float = 10.
    minimum_rms: float = .008
    profile_stages: bool = False

    def __post_init__(self):
        if self.provider not in ('embedding_ser','korean_fusion'):
            raise ValueError('Invalid emotion provider')
        if self.device not in ('auto', 'cpu', 'cuda'):
            raise ValueError('Invalid emotion device')
        if not all(math.isfinite(x) and 0 <= x <= 1 for x in (self.minimum_confidence,self.minimum_margin,self.minimum_rms)):
            raise ValueError('Invalid emotion score/silence thresholds')
        if not 0 < self.minimum_seconds <= self.maximum_seconds <= 60:
            raise ValueError('Invalid emotion duration bounds')
        if type(self.profile_stages) is not bool:
            raise ValueError('profile_stages must be boolean')

    @classmethod
    def load(cls):
        return cls(**yaml.safe_load((ROOT/'config/emotion.yaml').read_text(encoding='utf-8')))


def decision(scores, config):
    if set(scores) != set(LABELS):
        raise ValueError('Emotion scores must contain the four trained labels')
    values = [float(scores[label]) for label in LABELS]
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in values) or not math.isclose(sum(values),1.,abs_tol=1e-5):
        raise ValueError('Emotion scores must be finite normalized probabilities')
    ranking = sorted(zip(LABELS, values), key=lambda item:item[1], reverse=True)
    label, confidence = ranking[0]
    margin = confidence-ranking[1][1]
    accepted = confidence >= config.minimum_confidence and margin >= config.minimum_margin
    return attach_presentation(dict(status='accepted' if accepted else 'uncertain', label=label if accepted else None,
        candidate_label=label, confidence=confidence, margin=margin,
        label_space='korean-four-class',scores=dict(zip(LABELS, values)), confidence_semantics='uncalibrated model softmax'))


def unavailable(reason):
    return dict(status='unavailable', label=None, emoji=None, reason=reason)


def load_emotion_provider(config=None):
    config = config or EmotionConfig.load()
    if config.provider == 'embedding_ser':
        from backend.embedding_ser import EmbeddingSER
        return EmbeddingSER(config)
    return KoreanEmotionFusion(config)


class KoreanEmotionFusion:
    """Locally prepared trained early-fusion head, with strict weight/label loading.

    Equivalent encoder normalization/pooling to the model author's inference:
    https://github.com/furence-ai/Korean-SER-Benchmark
    No remote model code, untrained head or automatic download at inference.
    """
    def __init__(self, config=None):
        self.config = config or EmotionConfig.load()
        directory = ROOT/self.config.model_dir
        manifest = json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
        import torch
        from transformers import Wav2Vec2Config, Wav2Vec2Model, AutoModel, AutoTokenizer
        self.torch = torch
        torch.set_num_threads(4)
        self.device = ('cuda' if torch.cuda.is_available() else 'cpu') if self.config.device == 'auto' else self.config.device
        acoustic = torch.load(directory/'acoustic.pt', map_location='cpu', weights_only=True)
        fusion = torch.load(directory/'fusion.pt', map_location='cpu', weights_only=True)
        names = {int(k):v for k,v in acoustic['label_to_english'].items()}
        if tuple(names[i] for i in range(4)) != LABELS or names != {int(k):v for k,v in fusion['label_to_english'].items()}:
            raise ValueError('Audio/fusion class order mismatch')
        if acoustic['backbone'] != 'facebook/wav2vec2-large-xlsr-53' or fusion['embedding_dim'] != 2048:
            raise ValueError('Unexpected fusion encoder/dimensions')
        if fusion.get('text_backbone') != 'klue/roberta-large' or fusion['head_type'] != 'custom-utterance-mlp':
            raise ValueError('Unexpected trained text encoder/fusion head')
        self.encoder = Wav2Vec2Model(Wav2Vec2Config.from_pretrained(directory/'acoustic-config',local_files_only=True))
        state = acoustic['model_state']
        prefix = 'adapter.model.'
        self.encoder.load_state_dict({k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)}, strict=True)
        self.audio_head = self.make_head(acoustic, 1024)
        self.audio_head.load_state_dict({k[5:]:v for k,v in state.items() if k.startswith('head.')},strict=True)
        self.fusion_head = self.make_head(fusion, 2048)
        self.fusion_head.load_state_dict(fusion['model_state'],strict=True)
        self.tokenizer = AutoTokenizer.from_pretrained(directory/'text',local_files_only=True)
        self.text_encoder = AutoModel.from_pretrained(directory/'text',local_files_only=True,add_pooling_layer=False)
        for model in (self.encoder,self.audio_head,self.fusion_head,self.text_encoder):
            model.to(self.device).eval()
        self.audio_head_type = acoustic['head_type']
        self.max_seconds = min(self.config.maximum_seconds,float(acoustic.get('full_ft_max_audio_sec',10)))
        self.metadata = dict(provider='korean_trained_early_fusion', modality='audio+text',
            device=self.device, manifest=manifest, text_model='klue/roberta-large',
            labels=list(LABELS), text_pooling='attention-mask mean including special tokens; max length 64',
            thresholds=dict(confidence=self.config.minimum_confidence,margin=self.config.minimum_margin),
            note='text embeddings are not standalone text emotion probabilities')
        self.metadata['checkpoint_heads'] = dict(audio=self.audio_head_type,fusion='custom-utterance-mlp')
        self.metadata['emoji_structure'] = dict(version=STRUCTURE['confirmed_date'],
            asset_version=STRUCTURE['asset_version'],supported_roles=list(LABEL_MAPPING.values()),
            unsupported_roles=[x['id'] for x in STRUCTURE['items'] if x['id'] not in LABEL_MAPPING.values()],full_eight_role_recognition=False,
            mapping_policy='provisional_four_class_display_mapping')
        del acoustic, fusion, state

    def make_head(self, metadata, width):
        nn = self.torch.nn
        size, classes = metadata['hidden_dim'], metadata['num_classes']
        kind = metadata['head_type']
        if classes != 4:
            raise ValueError('Expected four-class emotion head')
        # Local names match the published checkpoint keys; all trained parameters
        # must load strictly. These generic MLPs do not introduce random heads.
        head = nn.Module()
        if kind == 'custom-utterance-mlp':
            layers = [nn.LayerNorm(width)]
            for first,last in ((width,size),(size,size)):
                layers.extend((nn.Linear(first,last),nn.GELU(),nn.Dropout(metadata['dropout'])))
            layers.append(nn.Linear(size,classes))
            head.net = nn.Sequential(*layers)
        elif kind == 'official-frame-mlp':
            head.pre_net, head.post_net = nn.Linear(width,size), nn.Linear(size,classes)
        elif kind == 'custom-frame-mlp':
            head.frame_proj = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,size),nn.GELU(),nn.Dropout(metadata['dropout']))
            head.post_pool = nn.Sequential(nn.Linear(size,size),nn.GELU(),nn.Dropout(metadata['dropout']),nn.Linear(size,classes))
        else:
            raise ValueError('Unsupported trained head: '+kind)
        return head

    def analyze(self, samples, text):
        started = time.perf_counter()
        samples = np.asarray(samples,dtype=np.float32)
        if samples.ndim != 1 or not np.all(np.isfinite(samples)):
            raise ValueError('Emotion audio must be finite mono PCM')
        if not text.strip():
            return unavailable('missing_transcript')
        if len(samples)/16000 < self.config.minimum_seconds:
            return unavailable('utterance_too_short')
        if len(samples)/16000 > self.max_seconds:
            return unavailable('utterance_too_long_for_matched_audio_text')
        if float(np.sqrt(np.mean(samples.astype(np.float64)**2))) <= self.config.minimum_rms:
            return unavailable('silence')
        torch = self.torch
        def checkpoint():
            if self.config.profile_stages and self.device.startswith('cuda'):
                torch.cuda.synchronize(self.device)
            return time.perf_counter()
        inference_start = checkpoint()
        with torch.inference_mode():
            wave = torch.from_numpy(samples[:int(self.max_seconds*16000)].copy()).unsqueeze(0).to(self.device)
            wave = (wave-wave.mean(1,keepdim=True))/torch.sqrt(wave.var(1,keepdim=True,unbiased=False)+1e-5)
            features = self.encoder(wave,attention_mask=torch.ones_like(wave,dtype=torch.long)).last_hidden_state
            audio_embedding = features.mean(1)
            if self.audio_head_type == 'official-frame-mlp':
                audio_logits = self.audio_head.post_net(torch.relu(self.audio_head.pre_net(features)).mean(1))
            elif self.audio_head_type == 'custom-frame-mlp':
                audio_logits = self.audio_head.post_pool(self.audio_head.frame_proj(features).mean(1))
            else:
                audio_logits = self.audio_head.net(audio_embedding)
            ser_end = checkpoint()
            tokens = self.tokenizer([text],return_tensors='pt',truncation=True,max_length=64,padding=True).to(self.device)
            hidden = self.text_encoder(**tokens).last_hidden_state
            mask = tokens['attention_mask'].unsqueeze(-1).to(hidden.dtype)
            text_embedding = (hidden*mask).sum(1)/mask.sum(1).clamp(min=1.)
            nlp_end = checkpoint()
            combined = torch.cat((audio_embedding,text_embedding),dim=1)
            logits = self.fusion_head.net(combined)
            scores = torch.softmax(logits.float(),dim=-1)[0].cpu().tolist()
            audio_scores = torch.softmax(audio_logits.float(),dim=-1)[0].cpu().tolist()
            fusion_end = checkpoint()
        result = decision(dict(zip(LABELS,scores)),self.config)
        result.update(audio_scores=dict(zip(LABELS,audio_scores)),modality='audio+text',
            processing_ms=(time.perf_counter()-started)*1000,
            audio_truncated=len(samples)>int(self.max_seconds*16000),
            text_token_limit=64, provider='korean_trained_early_fusion')
        if self.config.profile_stages:
            result['stage_metrics'] = dict(ser_ms=(ser_end-inference_start)*1000,
                nlp_ms=(nlp_end-ser_end)*1000,fusion_ms=(fusion_end-nlp_end)*1000)
        return result
