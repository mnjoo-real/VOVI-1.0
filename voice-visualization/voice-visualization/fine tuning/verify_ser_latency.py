"""Recompute all latency summaries and verify measured stages and report coverage."""
import csv
import json
import re
import numpy as np
from pathlib import Path


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))


def main():
    root=Path(__file__).resolve().parent;output=root/'results/ser-latency-2026-10-21'
    summary=json.loads((output/'summary.json').read_text(encoding='utf8'));meta=summary['metadata']
    calibrated=json.loads((root/'results/ser-calibration-abstention-2026-10-21/logit_verification.json').read_text(encoding='utf8'))
    assert len(summary['sources'])==18
    for name,sha in summary['sources'].items():assert sha==calibrated['models'][name]['checkpoint_sha256']
    heads=read(output/'head_measurements.csv');audio=read(output/'audio_measurements.csv')
    assert len(heads)==18*3*meta['head_repeats']
    assert len(audio)==18*3*meta['audio_repeats']
    assert len({(r['model'],r['duration_seconds'],r['repetition']) for r in audio})==len(audio)
    for r in audio:
        parts=sum(float(r[k]) for k in ['preprocess_ms','encoder_ms','va_projection_ms','head_post_ms'])
        assert abs(parts-float(r['total_ms']))<1e-6
        assert all(float(r[k])>=0 for k in ['preprocess_ms','encoder_ms','va_projection_ms','head_post_ms'])
        assert abs(float(r['rtf'])-float(r['total_ms'])/1000/float(r['duration_seconds']))<1e-12
    for r in summary['heads']:
        values=[float(x['ms']) for x in heads if x['model']==r['model'] and x['stage']==r['stage']]
        assert len(values)==r['n']==meta['head_repeats']
        assert min(values)>0
        for k,value in [('median_ms',np.median(values)),('mean_ms',np.mean(values)),('p95_ms',np.quantile(values,.95)),('min_ms',min(values)),('max_ms',max(values))]:
            assert abs(r[k]-value)<1e-9
    for r in summary['audio']:
        selected=[x for x in audio if x['model']==r['model'] and float(x['duration_seconds'])==r['duration_seconds']]
        values=[float(x['total_ms']) for x in selected]
        assert len(values)==r['n']==meta['audio_repeats']
        assert len({x['accepted'] for x in selected})==1
        assert abs(r['median_ms']-np.median(values))<1e-9
        assert abs(r['median_encoder_ms']-np.median([float(x['encoder_ms']) for x in selected]))<1e-9
    doc=root.parent/'docs/ser-dataset-model-comparison-2026-10-21.md';text=doc.read_text(encoding='utf8')
    sections=re.split(r'^## D[0-4][BU]? /',text,flags=re.M)[1:]
    assert len(sections)==18 and all('### Latency — CPU warm inference' in s for s in sections)
    assert '### Latency — 실제 CPU 측정' in text
    assert all((doc.parent/link).is_file() for link in re.findall(r'\]\(<([^>]+)>\)',text))
    result=dict(status='passed',models=18,head_measurements=len(heads),audio_measurements=len(audio),
        checks=['All 18 checkpoint hashes match previously verified models','All raw timing counts match declared repetitions','Nonnegative stages sum to total','RTF calculated from audio duration',
                'Summary statistics independently recomputed','Identical decisions across timing repeats',
                '18 individual latency sections and summary table; all links exist'])
    (output/'verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8');print(json.dumps(result))


if __name__=='__main__':main()
