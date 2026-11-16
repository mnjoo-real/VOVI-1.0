"""Copy high-confidence, correctly classified majority-agreed D0 test examples."""
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent.parent
LABELS = ['happiness', 'angry', 'disgust', 'fear', 'neutral', 'sadness', 'surprise']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    destination = WORKSPACE / 'audio'
    if not destination.is_dir():
        raise RuntimeError('Expected workspace/audio directory')
    previous = json.loads((destination / 'selection_manifest.json').read_text(encoding='utf8')) if (destination / 'selection_manifest.json').exists() else {'samples': []}
    old_files = [(destination / row['filename']).resolve() for row in previous['samples']]
    for path in old_files:
        if not path.is_relative_to(destination.resolve()) or path.suffix != '.wav':
            raise RuntimeError('Invalid previous output path')
    records = {}
    for dataset in ['4차년도', '5차년도', '5차년도_2차']:
        path = ROOT / 'fine tuning/results/va-g4' / dataset / 'va_records.jsonl'
        for line in path.read_text(encoding='utf8').splitlines():
            row = json.loads(line)
            records[dataset, row['wav_id']] = row
    prediction_file = ROOT / 'fine tuning/results/embedding-7emotion-2026-10-15/heads/embedding_test_predictions.csv'
    with prediction_file.open(encoding='utf-8-sig', newline='') as stream:
        predictions = list(csv.DictReader(stream))
    audio_index = {}
    for dataset in ['4차년도', '5차년도', '5차년도_2차']:
        for path in (WORKSPACE / 'emotion-dataset' / dataset).rglob('*.wav'):
            key = (dataset, path.stem)
            if key in audio_index:
                raise RuntimeError(f'Duplicate audio ID: {key}')
            audio_index[key] = path
    selected = []
    for label in LABELS:
        candidates = [r for r in predictions if r['prediction'] == r['majority_label'] == label and int(r['top_votes']) == 5]
        candidates.sort(key=lambda r: (-float(r['pred_' + label]), r['dataset'], r['wav_id']))
        choices = []
        for row in candidates:
            annotation = records[row['dataset'], row['wav_id']]
            assert len(annotation['votes']) == 5 and all(v == label for v in annotation['votes'])
            source = audio_index[row['dataset'], row['wav_id']]
            samples, rate = sf.read(source, dtype='float32', always_2d=True)
            mono = samples.mean(axis=1)
            duration = len(mono) / rate
            rms = float(np.sqrt(np.mean(mono.astype(float) ** 2)))
            if not .6 <= duration <= 60 or rms < .008:
                continue
            sha = digest(source)
            assert sha == annotation['prediction']['audio_sha256'], str(source)
            scores = {name: float(row['pred_' + name]) for name in LABELS}
            confidence = scores[label]
            margin = confidence - max(value for name, value in scores.items() if name != label)
            choices.append(dict(label=label, rank=len(choices)+1, dataset=row['dataset'], wav_id=row['wav_id'],
                source=str(source), filename=f"{label}/{len(choices)+1:02d}_{row['dataset']}_{row['wav_id']}.wav",
                split='test', votes=annotation['votes'], top_votes=int(row['top_votes']), confidence=confidence, margin=margin,
                passes_default_display=confidence >= .65 and margin >= .15,
                scores=scores, duration_seconds=duration, rms=rms, sha256=sha))
            if len(choices) == 5:
                break
        if len(choices) != 5:
            raise RuntimeError(f'{label}: only {len(choices)} suitable examples')
        selected.extend(choices)
    for path in old_files:
        if path.exists():
            path.unlink()
    for row in selected:
        target = destination / row['filename']
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(row['source'], target)
        assert digest(target) == row['sha256']
    manifest = dict(model='D0 + Embedding (embedding_mlp64)', calibrated=False,
        selection='Held-out test set; all five annotators agree; correct prediction; runtime duration/RMS gates; descending raw model confidence within each label. Display thresholds recorded, not required.',
        evidence='Existing full-recording D0 predictions, source audio hashes verified against extraction records. No new audio inference or human listening review.',
        prediction_source=str(prediction_file), prediction_sha256=digest(prediction_file), samples=selected)
    (destination / 'selection_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    with (destination / 'selection.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        fields=['label','rank','filename','dataset','wav_id','split','top_votes','confidence','margin','passes_default_display','duration_seconds','rms','sha256','source']
        writer=csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader(); writer.writerows(selected)
    lines=['# D0 + Embedding 시연 음성', '',
        '7개 감정별 5개씩, 총 35개 원본 WAV를 복사했습니다. 파일명 앞 번호가 해당 감정의 추천 순서입니다.', '',
        'D0의 기존 test 예측 중 평가자 5명 모두가 해당 감정에 만장일치하고 정답을 맞힌 음성을 선택했습니다. 길이/RMS 조건을 통과한 후보를 감정별 예측 확률 내림차순으로 정렬했습니다. 학습 데이터는 포함하지 않았습니다. 기본 표시 기준(confidence ≥ 0.65, margin ≥ 0.15)은 필수 선정 조건이 아니며, 통과 여부는 selection.csv의 passes_default_display에 기록했습니다. False인 파일은 기본 설정에서 표시가 보류될 수 있습니다.', '',
        '원본 전체 음성을 자르거나 변환하지 않았으며 추출 당시 오디오 SHA-256과 복사본의 일치를 확인했습니다. 실제 시연에서도 파일 전체를 입력하는 조건을 권장합니다. 마이크 재녹음이나 짧은 구간 분할 시 결과는 달라질 수 있습니다.', '',
        '이 자료는 높은 확률로 정답을 맞힌 시연용 선별 사례입니다. 확률은 개별 파일의 정확도를 뜻하지 않으며 전체 모델 성능 평가에는 사용하지 마세요. 별도 청취 검수나 이번 작업에서의 재추론은 수행하지 않았습니다.', '',
        '|감정|개수|선정 예측 확률 범위|', '|---|---:|---:|']
    for label in LABELS:
        group=[r for r in selected if r['label']==label]
        lines.append(f"|{label}|5|{min(r['confidence'] for r in group):.2%}–{max(r['confidence'] for r in group):.2%}|")
    lines.extend(['', '파일별 출처·평가자 응답·확률·길이는 `selection.csv`, 전체 확률과 SHA-256은 `selection_manifest.json`에 기록했습니다.'])
    (destination / 'README_KO.md').write_text('\n'.join(lines)+'\n', encoding='utf8')
    print(json.dumps(dict(destination=str(destination), files=len(selected), confidence_ranges={label:[min(r['confidence'] for r in selected if r['label']==label),max(r['confidence'] for r in selected if r['label']==label)] for label in LABELS}), ensure_ascii=False))


if __name__ == '__main__':
    main()

