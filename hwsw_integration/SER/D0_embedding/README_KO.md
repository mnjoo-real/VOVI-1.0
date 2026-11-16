# D0 + Embedding 이동용 모델

이 폴더 전체를 새 프로젝트에 복사한다. 경로는 이 폴더를 기준으로 계산되므로 다른 위치로 옮겨도 동작한다. 모델 파일은 로컬에서 읽으며 추론 중 다운로드하지 않는다. 별도 Python 환경에 의존성을 먼저 설치해야 한다.

## 모델과 파일 구조

```text
D0_embedding/
├─ __init__.py
├─ infer.py
├─ verify_bundle.py
├─ requirements.txt
├─ requirements-tested.txt
├─ bundle_manifest.json
├─ config/
│  ├─ embedding-ser.json
│  ├─ emotion.yaml
│  ├─ emoji-structure.json
│  └─ ser-emoji-mapping.json
├─ backend/
│  ├─ __init__.py
│  ├─ embedding_ser.py
│  └─ emoji_structure.py
├─ fine tuning/results/
│  ├─ cpu-pilot/
│  │  ├─ model_snapshot.json
│  │  └─ model/{config.json, preprocessor_config.json, model.safetensors}
│  ├─ embedding-7emotion-2026-10-15/
│  │  ├─ cache/identity.json
│  │  └─ heads/{embedding_mlp64.pt, protocol.json, selection_before_test.json, summary.json}
│  └─ ser-calibration-abstention-2026-10-21/parameters_before_test.json
└─ frontend/assets/twemoji-14.0.2/   # referenced SVGs and original graphics license
```

원본 프로젝트의 모델·설정·backend 상대 경로를 유지했다. 모델 가중치와 설정은 원본 파일 그대로다. `backend/embedding_ser.py`의 emoji import 한 줄만 패키지 내부 상대 import로 바꿔 다른 프로젝트의 `backend` 이름과 충돌하지 않도록 했다. `infer.py`는 이동용 진입점이다. 원본 backend의 `ROOT`는 이 폴더를 가리킨다.

- Encoder: frozen `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim`, revision `6eba34a2485ea31cb03600241787c3a5edab8626`.
- 학습 head: 전체 데이터 D0의 `embedding_mlp64.pt`, 입력 1024차원 → 64 Tanh → 7감정.
- train-only 정규화 mean/scale은 head checkpoint 안에 포함돼 있다.
- Label 순서: happiness, angry, disgust, fear, neutral, sadness, surprise.
- Encoder 파일은 약 661MB다. 학습 오디오·embedding SQLite·다른 모델 가중치는 포함하지 않았다.
- `model_snapshot.json`의 snapshot 절대 경로는 원본 출처 기록이다. 실행에는 `config/embedding-ser.json`의 상대 경로를 사용한다.

## 설치와 무결성 확인

```powershell
python -m pip install -r requirements.txt
python verify_bundle.py
```

PyTorch는 새 장치에 맞는 CPU/CUDA build를 선택한다. `requirements-tested.txt`는 원본 CPU 환경의 버전 기록이며 새 환경의 GPU 설정을 대신하지 않는다. 기존 `.venv`는 복제하지 않았다.

## CLI 실행

```powershell
# 폴더 안에서, 실제 WAV 경로 지정
python infer.py "C:/path/to/audio.wav" --device cpu

# 평가했던 온도 보정 + 기존 고정 confidence/margin 기준
python infer.py "C:/path/to/audio.wav" --device cpu --calibrated

# 온도 보정 + 별도로 dev에서 선택했던 표시 기준
python infer.py "C:/path/to/audio.wav" --device cpu --calibrated --policy dev

# 결과 저장, 단계별 측정
python infer.py "C:/path/to/audio.wav" --device cpu --profile-stages --output result.json
```

기본값은 원본과 같은 보정 전 확률, confidence≥0.65, margin≥0.15다. `--calibrated`는 저장된 D0_embedding 온도 T를 적용한다. `--policy dev`는 해당 온도에 맞춰 평가한 dev 선택 기준을 적용하며 `--calibrated`와 함께 사용한다. 기본 audio gate는 0.6~60초, 최소 RMS=0.008이다. 불확실하거나 유효하지 않은 음성은 중립으로 바꾸지 않고 uncertain/unavailable로 반환한다.

## 다른 프로젝트에서 import

새 프로젝트 루트 바로 아래에 이 폴더를 두고 다음과 같이 사용한다.

```python
from D0_embedding import D0EmbeddingModel

model = D0EmbeddingModel(device="cpu")  # 한 번 로딩해서 재사용
result = model.analyze_file("audio.wav")
print(result.get("scores"))            # 7감정 확률
print(result.get("candidate_label"))   # 보류와 관계없는 최고 후보
print(result.get("label"))             # accepted일 때만 감정 label

# 선택적으로 보정 적용
calibrated_model = D0EmbeddingModel(device="cpu", calibrated=True, policy="dev")
```

NumPy PCM 입력은 `model.analyze(samples, sample_rate=48000)` 형태다. mono는 `(frames,)`, stereo는 `(frames, channels)`이며 평균 mono 변환과 16kHz resampling을 수행한다. `scores`는 감정 세기나 arousal이 아니다. temperature 보정은 원래 감정 순위를 유지한다.

emoji 관련 출력은 함께 복제한 현재 `config/ser-emoji-mapping.json`을 사용한다. `emoji_selection.asset`의 `assets/...` 경로는 `frontend/`를 정적 루트로 삼았을 때의 경로다. 감정 확률만 필요하면 `scores`를 사용한다. 실제 음성–emoji 적합도는 별도 사용자 검증 대상이다.

## 출처와 검증

`bundle_manifest.json`에 파일별 원본 상대 경로·원본 SHA-256·복제본 SHA-256·변경 내역을 기록했다. `python verify_bundle.py`는 외부 원본 폴더 없이 복제본의 무결성을 확인한다. 추론에 원본 프로젝트 절대 경로나 학습 데이터는 필요하지 않다.

Encoder의 모델 출처와 revision, 기존 학습 설정 및 평가 요약을 원래 디렉토리에 보존했다. Twemoji graphics 라이선스는 `frontend/assets/twemoji-14.0.2/LICENSE-GRAPHICS`에 원문을 복제했다. Encoder 모델의 배포 조건은 원본 모델 출처의 조건을 따른다.
