"""Offline D0 embedding inference, both standalone CLI and importable package."""
import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import yaml
from scipy.signal import resample_poly

if __package__:
    from .backend.embedding_ser import EmbeddingSER
else:
    from backend.embedding_ser import EmbeddingSER

ROOT=Path(__file__).resolve().parent


class D0EmbeddingModel:
    """Initialize once, then reuse analyze_file() / analyze() for many utterances."""
    def __init__(self,device=None,calibrated=False,policy='fixed',profile_stages=False):
        if policy not in ('fixed','dev'):raise ValueError('policy must be fixed or dev')
        if policy=='dev' and not calibrated:raise ValueError('Dev policy requires calibrated=True')
        config=yaml.safe_load((ROOT/'config/emotion.yaml').read_text(encoding='utf8'))
        if device is not None:config['device']=device
        if config['device'] not in ('auto','cpu','cuda'):raise ValueError('device must be auto/cpu/cuda')
        config['profile_stages']=profile_stages
        self.calibrated=bool(calibrated);self.policy=policy;self.temperature=1.
        calibration_path=ROOT/'fine tuning/results/ser-calibration-abstention-2026-10-21/parameters_before_test.json'
        if calibrated:
            parameters=json.loads(calibration_path.read_text(encoding='utf8'))['D0_embedding']
            self.temperature=float(parameters['temperature'])
            if policy=='dev':
                selected=parameters['policy']
                if selected['force_abstain']:raise ValueError('D0 dev policy unexpectedly abstains on all inputs')
                config['minimum_confidence']=float(selected['confidence'])
                config['minimum_margin']=float(selected['margin'])
        self.engine=EmbeddingSER(SimpleNamespace(**config))
        if calibrated:
            torch=self.engine.torch
            class TemperatureHead(torch.nn.Module):
                def __init__(self,head,temperature):
                    super().__init__();self.base_head=head;self.temperature=temperature
                def forward(self,features):return self.base_head(features)/self.temperature
            self.engine.head=TemperatureHead(self.engine.head,self.temperature).eval()
            self.engine.metadata['thresholds']['calibrated']=True
        self.engine.metadata.update(calibrated=self.calibrated,temperature=self.temperature,display_policy=policy)

    def analyze(self,samples,sample_rate=16000):
        if not isinstance(sample_rate,(int,np.integer)) or sample_rate<=0:raise ValueError('Positive integer sample rate required')
        audio=np.asarray(samples,dtype=np.float32)
        if audio.ndim==2:audio=audio.mean(axis=1) # (frames, channels)
        if audio.ndim!=1 or not len(audio) or not np.isfinite(audio).all():raise ValueError('Finite nonempty PCM audio required')
        if sample_rate!=16000:
            divisor=math.gcd(int(sample_rate),16000)
            audio=resample_poly(audio,16000//divisor,int(sample_rate)//divisor).astype(np.float32)
        result=self.engine.analyze(audio)
        result.update(calibrated=self.calibrated,temperature=self.temperature,display_policy=self.policy)
        if self.calibrated and 'scores' in result:
            result['confidence_semantics']='temperature-scaled five-rater soft-label probabilities; not arousal or majority correctness probability'
        return result

    def analyze_file(self,path):
        audio,rate=sf.read(str(path),dtype='float32',always_2d=True)
        return self.analyze(audio,rate)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audio',type=Path)
    parser.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    parser.add_argument('--calibrated',action='store_true')
    parser.add_argument('--policy',choices=['fixed','dev'],default='fixed')
    parser.add_argument('--profile-stages',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    model=D0EmbeddingModel(args.device,args.calibrated,args.policy,args.profile_stages)
    result=model.analyze_file(args.audio)
    payload=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)
    if args.output:args.output.write_text(payload+'\n',encoding='utf8')
    print(payload)


if __name__=='__main__':main()
