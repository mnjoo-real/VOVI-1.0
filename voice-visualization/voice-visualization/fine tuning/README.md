# VA extraction / annotation combinations

## 학습·이모지 연결 실행 계획 (2026-10-15)

사용자가 단계별 실행을 요청했다. 이전의 학습 보류 상태를 갱신하며,
1단계 학습을 완료했다. 사용자 요청으로 **실제 일반 청취·DHH 사용자 평가는 보류하고 future work**로 둔다.
현재는 학습한 SER head를 실제 전체 오디오 파이프라인에 연결하는 공학 실행 단계다.

### 현재 실행: 학습한 SER → 근거를 명시한 임시 emoji 매핑

마이크 직접 실행용 **`notebooks/live_microphone_embedding_ser_gpu.ipynb`**를 추가했다.
현재 PC는 Intel Arc이며 현재 Python의 CUDA 사용 가능 여부는 false다.
브라우저 Google Colab의 T4 GPU에서 이 노트북을 순서대로 실행한다.
첫 셀은 파일 추출, 두 번째는 설치, 세 번째는 모델 다운로드,
네 번째는 GPU 모델 준비 후 노트북 내 마이크 화면을 표시한다.
**Run all은 마지막 종료 셀까지 실행하므로 사용하지 말고**, 네 번째 셀까지 실행한 뒤
화면에서 마이크 시작을 누른다. 브라우저 마이크 권한이 필요하다.
마이크 음성을 Colab으로 전송하며 STT·정렬·SER 모두 CUDA인지 확인하고 시작한다.
기존 live-v1 및 Ahn 시각화와 임시 6개 emoji 정책을 사용한다.
발화 확정 후 결과가 표시되므로 지연이 있으며, 실제 Colab 마이크 연결·지연은 아직 미검증이다.
포트 연결은 Colab의 `serve_kernel_port_as_iframe`을 사용한다. 별도 공개 터널은 만들지 않는다.
종료는 화면의 마이크 종료 → 기록 저장(선택) → 마지막 서버 종료 셀 순서다.
사용자 평가를 재개하는 작업이 아니라 개발자 구동 점검이며 기존 future work 보류는 유지한다.

`config/ser-emoji-mapping.json`에 Happiness→😄, Sadness→😢, Angry→😡,
Neutral→😐, Fear→😰, Surprise→😮를 기록했다. Disgust는 확정 8개 자산 안에
대응하는 표현이 없어 표시를 보류한다. 😌·😍는 현재 7감정 label만으로 구분할 수 없어
사용하지 않는다. 기존 8개 구조와 실제 설문 VA 좌표는 유지하며 이번 실행에는 6개만 사용한다.
이 매핑은 감정 이름과 얼굴 표현의 의미 대응에 기반한 **임시 공학 정책**이다.
SER의 기존 내부 지표는 감정 예측의 근거이지 음성–emoji 적합도 검증 근거가 아니다.

사용 모델은 frozen audEERING encoder + **실제 학습한 embedding_mlp64 head**다.
encoder 자체를 fine-tuning한 것으로 설명하지 않는다. embedding-only branch 안의 head는
dev CE로 선택됐고, 입력 단순성과 기존 실험 연결을 위해 이 branch를 사용한다.
7개 확률을 모두 유지한 상태에서 confidence≥0.65, margin≥0.15를 적용한다.
이는 기존 미보정 공학 값이며 test 또는 이번 녹음으로 조정하지 않는다.
Disgust를 지워 확률을 재정규화하거나 confidence를 A/세기로 바꾸지 않는다.

`backend/embedding_ser.py`가 학습 checkpoint와 train-only scaler, encoder SHA,
label 순서·고정 분할을 확인해 실행한다. `config/emotion.yaml`의 provider가
`embedding_ser`이면 live와 replay enrichment에서 같은 모델을 사용한다.
이전 audio+text fusion은 `korean_fusion` provider로 보존한다.

```powershell
# 실제 45.06초 녹음: STT·음절 정렬·Ahn 시각화·새 SER 연결 전체 실행
.venv/Scripts/python.exe scripts/benchmark_gpu_pipeline.py --audio data/audio/speech_debug.wav --seconds 45.06 --device cpu --output "fine tuning/results/provisional-full-pipeline-2026-10-15/full_pipeline_cpu.json"
# 17분 전체 녹음: canonical STT/음절 정렬/시각화 재사용, 471구간에 새 SER 실행
.venv/Scripts/python.exe scripts/enrich_emotions.py --timeline data/processed/speech_full_timeline.json --audio data/audio/speech_full.wav --output data/processed/speech_full_embedding_ser_timeline.json
# Colab T4/G4용 새 통합 notebook: 기존 실행 notebook은 덮어쓰지 않는다
.venv/Scripts/python.exe scripts/build_t4_notebook.py
```

전체 오디오 GPU notebook은 **`notebooks/full_audio_embedding_ser_gpu.ipynb`**다.
17분 전체 원본(1027.09초)·학습 head·자산을 포함하며 STT부터 전체를 다시 실행한다.
Drive의 `0_VOVI/fine tuning/provisional-full-pipeline-2026-10-15/full-audio/`에 상세 결과를 저장한다.
생성 명령은 `.venv/Scripts/python.exe scripts/build_t4_notebook.py --full-audio`다.
별도의 짧은 버전 `notebooks/full_pipeline_embedding_ser_gpu.ipynb`는 45.06초 실제 음성을 사용한다.
두 notebook 모두 같은 pinned encoder를 내려받고, 기존 출력이 있는 notebook은 덮어쓰지 않는다.
사용자 적합도, 한국어 실제 회의 정확도, 마이크/네트워크 전체 지연은 아직 검증하지 않았다.

#### 실제 로컬 구동 확인

[실행 보고서](results/provisional-full-pipeline-2026-10-15/README.md)에 실제 결과와 한계를 기록했다.
`korean_sample.wav` 15.872초 전체를 STT부터 실행해 PASS를 확인했다. 최종 자막 2개·33단어,
새 SER의 두 예측은 모두 uncertain이라 새 emoji는 선택하지 않았다. 계산 RTF는 17.58로
현재 CPU에서 실시간 속도를 내지 못했다. 실제 녹음을 보고 확신 기준을 낮춰 강제 표시하지 않았다.

기존 전체 녹음의 첫 12구간(62.72초)에서는 새 SER를 실제 추론했고 accepted 4개(😄 1회,
😡 3회), uncertain 7개, unavailable 1개다. 기존 canonical STT/정렬/시각화를 보존해
`data/processed/speech_embedding_ser_diagnostic_timeline.json`과 PCM 재생 오디오를 만들었다.
이는 부분 진단본이고 17분 전체 처리 완료 결과가 아니다. 17분 로컬 enrichment는
12/471개 결과만 재개 가능한 cache로 보존했고, 전체 실행은 새 GPU notebook으로 진행한다.

현재 진단본 재생: **http://127.0.0.1:8004/frontend/?timeline=../data/processed/speech_embedding_ser_diagnostic_timeline.json**

일반 청취/DHH 평가 서버는 중지했다. 실제 응답은 0개로 유지하며 준비물은 future work로 보존한다.
모델 연결·매핑 검사와 실제 실행은 사람이 판단한 정확도나 적합도 검증을 대체하지 않는다.

1. **7감정 soft-label 학습**
   - 음성당 `q[c] = 해당 감정 표 수 / 5`를 정답으로 만들고 soft cross-entropy로
     학습한다. 복합 감정·동률을 포함한다. 합의도를 다시 표본 가중치로 곱하지 않고,
     평가 세기 0/1/2는 별도 보존한다. VA 예측값을 회귀 정답으로 사용하지 않는다.
   - **1A: VA-only 기준 실험부터 실행한다.** 기존 추출 V/A 두 값만 입력한다.
     학습 집단의 감정 분포를 출력하는 prior, 선형 softmax, 작은 MLP를 비교한다.
     encoder 가중치는 바꾸지 않고 emoji 좌표·규칙도 학습에 넣지 않는다.
   - **1B: 다음 비교는 고정 음성 encoder embedding → 작은 7감정 head다.**
     같은 분할·정답·지표로 VA-only와 비교하고, embedding+VA도 비교한다.
     전체 embedding 추출 비용과 저장량을 먼저 측정한 뒤 재개 가능한 캐시로 추출한다.
     encoder 미세조정은 이 비교 결과와 자원을 확인한 후 후속 실험으로 둔다.
2. **음성–8이모지 적합도 평가 확보 — 보류 / future work**
   - 연차·7감정·합의도·평가 세기·VA 분포를 고려해 음성을 선정한다.
     동일한 Twemoji 8개와 ‘적합 없음’을 제시하고 복수 평가자의 응답을 보존한다.
     기존 7감정 label을 임의의 emoji 정답으로 치환하지 않는다.
3. **7감정 head와 8이모지 적합도 head 연결**
   - 전체 음성에는 감정 loss, 적합도 평가가 있는 음성에는 emoji loss를 추가한다.
     λ는 개발 집단에서 결정한다. 이모지 VA는 관측 prototype으로 보존하며 A를 정렬하지 않는다.
4. **표시·시간적 갱신 평가**
   - 보류 정책·혼동·확률 보정·실제 시간순 갱신을 별도 평가한다.
     emoji 확률의 좌표 가중평균은 표시 분포 중심이며 검증된 음성 VA 정답이 아니다.

### 1A 고정 실험 규약 — 결과를 보기 전 기록

- 입력: 세 연차 `results/va-g4/<year>/va_records.jsonl`의 성공 음성 43,975개.
  원본과 해시를 기록하고 음성당 한 행을 사용한다. 누락 16개는 학습하지 않는다.
- seed=20261015. 연차×유일 최다 감정(최다 동률은 tie)의 층 안에서 음성 해시를
  고정 seed로 섞어 train/dev/test 약 70/15/15로 나눈다. 분할 manifest를 저장한다.
  동일 음성 SHA가 분할을 넘지 않는지 검사한다. 화자/세션 ID가 없어 **화자 독립은 미보장**이다.
  전체 분포를 이미 탐색했으므로 test는 탐색적 내부 holdout이며 외부 검증이 아니다.
- 표준화 평균/SD와 prior는 train에서만 계산한다. train은 자연 빈도를 유지한다.
  선형 softmax와 hidden=16 Tanh MLP를 각각 최대 300 epoch로 학습한다.
  Adam 학습률은 각각 0.03 / 0.01, weight decay=0.0001, patience=40이다.
  dev soft cross-entropy로 checkpoint와 모델을 선택한다. test로 재선정하지 않는다.
- 주 지표: 음성당 soft cross-entropy와 Brier score. 전체/연차/합의도/조합별로 보고한다.
  3표 이상 엄격 다수결 집단에서는 macro-F1·UAR·혼동행렬도 보고한다.
  동률을 임의의 hard 정답으로 만들지 않는다. 테스트에서 모델 선택·threshold 탐색은 하지 않는다.
- 산출물: 분할·원본 SHA·전처리·학습 곡선·선택 근거·checkpoint·holdout 예측·지표.
  학습은 별도 연구 경로이며 운영 four-class provider와 표시 threshold를 바꾸지 않는다.

현재 로컬 PyTorch는 CPU 환경(CUDA 없음)이다. 1A는 저장된 VA를 사용하므로
오디오 재추론 없이 실행한다. 1B 전체 embedding 추출은 별도 계산 작업이다.

### 1A 실행 결과

**1A와 1B 완료.** 1B는 Tesla T4에서 실행하고 다운로드한 결과의 무결성과 예측 재현을 확인했다.
1A [학습 보고서](results/soft-label-va-2026-10-15/README.md)에
고정 분할과 학습 결과를 저장했다. train 30,805 / dev 6,585 / test 6,585개이며,
dev soft CE로 16-unit MLP를 선택했다. 평가자 응답·세기·원본 해시를 보존했다.

| Test 지표 | train prior 기준 모델 | 선택된 VA-only MLP |
|---|---:|---:|
| soft cross-entropy ↓ | 1.6770 | 1.6242 |
| Brier (7클래스 합) ↓ | 0.4328 | 0.4070 |
| 엄격 다수결 macro-F1 ↑ | 0.0849 | 0.1291 |
| 엄격 다수결 UAR ↑ | 0.1429 | 0.1700 |

soft 분포 지표는 test 전체 6,585개, hard 지표는 3표 이상 다수결 5,481개 기준이다.
MLP의 hard argmax가 Angry/Sadness 두 label에만 몰리고 나머지 5종 recall은 0이다.
따라서 기준 모델 대비 분포 예측 개선은 있으나 현재 7감정 인식 성능은 낮다.
이 결과로 운영에 연결하거나 test를 보며 재조정하지 않고, 다음은 동일 분할의 embedding 비교다.
이는 이번 VA-only 설정의 결과이며 모든 VA 기반 모델의 성능 한계를 입증한 것은 아니다.

```powershell
.venv/Scripts/python.exe "fine tuning/test_va_soft_labels.py" -v
.venv/Scripts/python.exe "fine tuning/train_va_soft_labels.py"
.venv/Scripts/python.exe "fine tuning/verify_va_soft_labels.py"
```

학습 명령은 완료된 run을 덮어쓰지 않는다. `--output`으로 새 경로를 지정해 재현할 수 있다.
검증 명령은 재학습 없이 원본/정답/분할/전처리와 checkpoint→저장 예측 일치를 확인한다.

### 1B: embedding 기반 비교 — Colab GPU 실행 및 결과 확인 완료

사용자는 전체 추출·학습을 로컬 CPU 대신 Colab에서 실행하고 실제로 **Tesla T4**를 사용했다.
[embedding_soft_labels_g4.ipynb](embedding_soft_labels_g4.ipynb)는 CUDA GPU 런타임에서
위에서 아래로 모두 실행한다. 소스·5명 응답·1A 고정 분할·VA 기준 결과는 노트북에
포함되어 있어 추가 업로드가 필요 없다. 오디오와 모델 가중치는 포함하지 않는다.

- Drive 입력: `MyDrive/0_VOVI/emotion-dataset/4차년도.zip`, `5차년도.zip`, `5차년도_2차.zip`.
  정답은 내장된 기존 manifest를 사용한다. ZIP과 원본 CSV는 수정하지 않는다.
- Drive 출력: `MyDrive/0_VOVI/fine tuning/embedding-7emotion-2026-10-15/`.
  `cache/embeddings.sqlite`에 발화별로 commit하고 중단 후 같은 경로에서 재개한다.
  `heads/README.md`와 `heads/summary.json`에서 VA-only와 결과를 비교한다.
- 모델: 기존 audEERING revision `6eba34a2485ea31cb03600241787c3a5edab8626`.
  첫 실행에 pinned snapshot을 내려받고 로컬 검증 모델의 파일 SHA와 비교한다.
  encoder는 고정한다. 전체 발화를 16kHz mono로 처리하고 마지막 hidden state를
  시간 평균한 1,024차원 embedding을 사용한다. cropping/chunk 대체는 하지 않는다.
- 입력 방식: embedding 1,024차원 / embedding+기존 VA 1,026차원.
  각 방식에서 선형 softmax와 hidden=64 Tanh MLP를 비교한다. Adam 학습률은
  0.003 / 0.0015, weight decay=0.0001, 최대 150 epoch, patience=20, full batch,
  seed=20261015다. 표준화는 train만 사용하고 방식별 dev CE 승자만 test에서 평가한다.
  규약은 GPU 결과를 보기 전에 기록했으며 test를 보고 후보를 추가하지 않는다.
- 같은 음성 ID·오디오 SHA·정답·1A test coverage를 검사한다. 전체 43,975개 embedding이
  준비되기 전에는 본 학습을 거부한다. 완료된 head 실험은 test를 재평가하지 않고 결과만 표시한다.
  원시 벡터 payload는 180,121,600 bytes(약 172 MiB), SQLite·오디오 임시 공간은 별도다.

로컬 실제 train 음성 15개의 추출은 성공했고 기존 VA와의 최대 절대 오차는
0.00007385였다. 해당 실제 embedding으로 작은 head의 3회 gradient update와 유효한
7감정 확률 출력을 확인했다. 이는 실행 경로 검증이며 **전체 정확도 결과가 아니다**.
아래 표는 전체 GPU 실행 결과다. 이전 로컬 pilot 결과는
`results/embedding-pilot-2026-10-15/pilot_summary.json`과 `head-smoke/smoke.json`에 있다.

```powershell
.venv/Scripts/python.exe "fine tuning/test_embedding_workflow.py" -v
.venv/Scripts/python.exe "fine tuning/build_embedding_notebook.py"
```

`extract_frozen_embeddings.py`는 원본 SHA·모델·분할·VA 재현 오차를 확인하고 SQLite에
벡터를 저장한다. `train_embedding_soft_labels.py`는 head 학습·dev 선택·고정 test 비교 및
저장 checkpoint의 예측 재현 검사를 수행한다. 합성 fixture의 end-to-end 테스트는 구현
검증이며 사람의 평가나 실제 데이터 성능으로 보고하지 않는다.

#### T4 전체 실행 결과와 다운로드 검증

[원본 결과 보고서](results/embedding-7emotion-2026-10-15/heads/README.md)와
[로컬 상세 점검](results/embedding-7emotion-2026-10-15/local-review/README.md)을 보존했다.
43,975개 embedding 전체 추출 완료·오류 0개, T4 전체 추출 셀 8,048초(약 2시간 14분),
head 학습/평가 6.95초다. 최대 VA 재현 오차는 0.00050095로 설정 허용 범위 안이다.

| 모델 | test soft CE ↓ | Brier ↓ | 다수결 macro-F1 ↑ | 다수결 UAR ↑ |
|---|---:|---:|---:|---:|
| VA-only | 1.6242 | 0.4070 | 0.1291 | 0.1700 |
| Embedding-only | 1.1998 | 0.2318 | 0.6414 | 0.6109 |
| Embedding+VA | 1.2052 | 0.2333 | 0.6439 | 0.6075 |

두 입력 방식 모두 dev CE로 64-unit MLP를 선택했다. soft 지표는 6,585개 전체 test,
hard 지표는 3표 이상 엄격 다수결 5,481개 기준이다. Embedding-only의 해당 accuracy는
70.06%이고 7개 label 모두 예측한다. VA 추가는 test macro-F1만 소폭 높고 CE·Brier·UAR은
나빠 일관된 추가 이점을 확인하지 못했다. feature mode를 test로 재선정하지 않는다.

Embedding-only의 감정별 recall은 Happiness 66.1%, Angry 57.5%, Disgust 46.7%,
Fear 54.0%, Neutral 59.3%, Sadness 86.7%, Surprise 57.4%다. Angry 285개와
Neutral 181개가 Sadness로 혼동된다. 연차별 macro-F1도 0.443 / 0.447 / 0.637로
다르다. 합의도 3/5·4/5·5/5 집단의 accuracy는 53.2% / 69.4% / 85.8%이나,
합의도에 따라 감정·연차 구성이 달라지므로 감정 세기나 인과 효과로 해석하지 않는다.

노트북의 6개 code cell이 모두 완료됐고 마지막 JSON 전체가 다운로드한 summary와
일치한다. SQLite integrity_check=ok, 전체 벡터 유한값·차원, 고정 분할 바이트 일치,
원본 정답·train-only 표준화·dev 선택·예측 지표와 혼동행렬을 확인했다. 다운로드한
checkpoint에서 예측을 CPU로 재현했을 때 T4 저장 확률과 최대 차이는 약 0.00000048이다.
화면의 truncated 표시가 있어도 확인한 결과 파일의 잘림/누락은 없다. progress.json의
43,950개는 25개 단위 중간 스냅샷이며 최종 DB와 extraction_summary는 43,975개 완료다.

두 MLP 모두 사전 상한 150 epoch에서 dev 최솟값을 기록했다. 수렴 완료를 단정하지 않으며
추가 epoch 실험은 별도 규약으로 수행해야 한다. 화자 독립·실제 회의·VA 회귀·emoji 적합도
검증은 아직 아니다. 운영 모델과 threshold는 변경하지 않았다.

```powershell
.venv/Scripts/python.exe "fine tuning/review_embedding_results.py"
```

이 검증은 재학습 없이 기존 산출물만 재계산한다. `local-review/validation.json`에
파일 SHA와 검증 결과, `per_label_metrics.csv`에 두 모델의 감정별 지표를 기록한다.

## 2단계: 음성–8이모지 적합도 — 실제 사용자 평가 보류 / future work

**사용자 요청으로 실제 평가를 보류했다.** 아래의 표본·도구·배정 계획은 향후 평가를 위한
준비물로 보존한다. 실제 응답은 0개다. 재개 요청 전 모집·수집·사용자 평가 완료를 주장하지 않는다.
추후 일반 청취/DHH 집단별 음성–emoji 적합도와 평가 불가율, 혼동 및 사용성을 확인한다.

사용자가 **일반 청취 집단과 DHH 집단을 구분**하고 **두 집단 모두 음성만 제시**하기로
선택했다. 평소 청각 보조기기 사용을 허용하며 사용 여부를 기록한다. 청취 불가·판단 불가는
별도 응답이며 ‘적합 없음’ 또는 😐로 바꾸지 않는다. 두 집단을 자동으로 합치지 않는다.

[평가 패키지 안내](results/audio-emoji-suitability-2026-10-15/README.md)에 실행·배정·저장
방법을 기록했다. 현재 실제 사람의 응답은 **0개**이며 모집·평가 완료를 뜻하지 않는다.

- 84개 pilot 음성: 기존 7감정 다수결별 10개씩 70개 + 다수결 없는 14개.
  전부 기존 train에서 선정하고 dev/test는 제외했다. 다수결별 연차 할당은 3/3/4,
  다수결 없는 음성은 5/5/4다. 각 셀에서 기존 표 수·별도 평가 세기·V/A·길이의
  구간을 가능한 범위에서 분산해 고른다. 모델 예측은 선정에 사용하지 않는다.
- 집단별 21개 묶음(B01–B21), 묶음당 본 문항 20개+비공개 반복 2개.
  각 음성에 집단별 서로 다른 5명이 응답하는 배정이다. 계획 최소 21명씩 총 42명,
  본 응답 840개·반복 포함 924개다. pilot 기본 운영값이며 검정력 계산 결과가 아니다.
- 8개 각각 적합도 0–3과 최적 선택 1개를 수집한다. 모두 0일 때 ‘적합 없음’을 선택한다.
  평가 불가는 이유와 재생 기록만 남긴다. 반복 문항은 본 학습 표 수에 더하지 않는다.
- 평가자에게 감정표·평가 세기·VA·model scores·선정 그룹·반복 여부를 표시하지 않는다.
  emoji 순서는 참여자 코드별로 섞되 해당 참여자의 세션 내에서는 유지한다.
  Twemoji 14.0.2 원본 자산과 전체 원본 WAV를 사용하고 A 좌표를 정렬하지 않는다.
- 단일 브라우저 자동 저장 + JSON 내보내기 방식의 **로컬 감독형 pilot 도구**다.
  자동 서버 수집·온라인 배포는 아직 구현하지 않았다. 실제 평가 후 응답 JSON을
  연구자가 `results/audio-emoji-suitability-2026-10-15/responses/`에 모은다.
  웹에는 `public/`만 제공하며 연구자용 선정표와 응답은 제공하지 않는다.

저장소 루트에서 다음을 실행하고 **http://127.0.0.1:8010**을 연다.

```powershell
.venv/Scripts/python.exe -m http.server 8010 --bind 127.0.0.1 --directory "fine tuning/results/audio-emoji-suitability-2026-10-15/public"
```

연구자가 집단별 중복 없는 참여자 코드와 묶음을 배정한다. 한 사람이 여러 묶음 또는
양쪽 집단에 중복 참여하지 않게 관리해야 한다. 브라우저 코드나 재생 이벤트는 실제 신원·청취의
인증이 아니다. DHH 전체 집단에 대한 일반화는 하지 않으며 청취 불가율도 결과에 포함한다.

```powershell
.venv/Scripts/python.exe "fine tuning/test_audio_emoji_study.py" -v
.venv/Scripts/python.exe "fine tuning/collect_audio_emoji_ratings.py"
```

집계기는 파일 재수출 중복을 제거하고 충돌·다중 집단/묶음 참여 코드·잘못된 응답을 거부한다.
집단별 9선택 분포(8개+none), none 비율, 평가 불가 사유·수, 8개 순서척도 평균을 별도로 보존한다.
8개 조건부 분포는 none을 제외한 분모를 명시한다. none만 있거나 평가 불가뿐이면 8개 분포를
생성하지 않는다. 그룹·음성별 유효한 5개 참여자 코드 도달 여부를 표시하며 부족을 정답으로
채우지 않는다. 실제 사람의 독립성은 코드만으로 증명되지 않는다. 반복 불일치는 보고하고 자동
제외하지 않는다. 최종 모델 학습용 규모·개발/평가용 이모지 정답은 이 pilot 이후 별도로 확보한다.

84개 실제 WAV의 SHA·선정 train-only·8개 자산 일치·각 음성 5회 배정과 응답 검증을
6개 테스트로 확인했다. 테스트 응답은 메모리 안의 합성 fixture이며 실제 responses/에 저장하지
않는다. 현재 집계의 응답·참여자는 0이고 label 분포는 비어 있다.

## 8개 emoji 확정 및 7 label별 VA 통계 (2026-10-15)

확정 emoji는 baseline 😢·😐·😌, middle 😰·😄, high 😡·😮·😍의 3–2–3 구조다.
`config/emoji-structure.json`의 `neutral_relative` 관측값을 실제 좌표로 사용한다.
3–2–3은 대략적인 구성 그룹이며 A를 고정하거나 정렬하지 않는다.
😮도 실제 관측 A=0.389를 유지한다. 별도의 설계 좌표와 숫자 층 높이는 없다.
분류 threshold는 미정이다. relative refresh 실험도 같은 8개 관측 중심점을 사용한다.

[7 label별 VA 통계 보고서](results/va-g4/label-statistics-2026-10-15/README.md)에
전체·연차별 평균/SD/중앙값/사분위수와 1/5–5/5 일치도별 통계를 기록했다.
대표 집단은 단일 비중립 감정+Neutral의 비중립 3표 이상 및 Neutral 5표다.
복합 감정 포함 엄격 다수결·정확한 5표 조합·지지도 가중 평균도 별도 CSV로 남긴다.
한 음성을 한 관측치로 세며, 표 수와 평가자가 매긴 세기는 구분한다.

```powershell
python "fine tuning/summarize_label_va.py"
```

43,991개 중 성공 43,975개, 음성 누락 16개다. 대표 집단 19,095개의 평균은
Happiness (V=0.453, A=0.476), Angry (0.441, 0.482), Disgust (0.406, 0.460),
Fear (0.408, 0.426), Neutral (0.408, 0.376), Sadness (0.390, 0.333),
Surprise (0.436, 0.490)다. 이는 보정 전 모델 출력이며 설문 zero-base 좌표가 아니다.
Happiness 대표 집단의 98.3%가 5차년도_2차이고 5차년도 Neutral 5표는 3개라서
통합 평균만으로 경계를 정하지 않는다. 아래 기존 점검은 이 상세 통계와 함께 읽는다.

This folder is the separate workspace for subsequent adaptation research.
Current phase: seven-emotion soft-label heads on frozen VA and encoder embeddings trained and audited;
encoder fine-tuning and production threshold changes have not started. The existing live emotion provider
is Korean four-class fusion; audEERING is the separately selected VA provider.

## 전체 VA 추출 완료 및 중간 점검 (2026-10-15)

세 연차 43,975개 음성의 G4 추론을 완료했다. 누락은 4차년도 16개이며
추론 오류는 0개다. 내려받은 결과는 `results/va-g4/<year>/`에 보존한다.
노트북 출력뿐 아니라 CSV 원본·평가자 응답·JSONL·평가자별 CSV·SQLite의
정합성과 SQLite 무결성을 확인했다(`results/va-g4/validation_report.json`).

[전체 VA 중간 점검](results/va-g4/interim-review/README.md)에 분포·연차 차이·
감정별 겹침·합의도/평가 세기 관계와 그림을 기록했다. A는 일부 감정 차이를
반영하지만 V는 특히 분노/행복 간 분리가 약하다. 이 점검은 정확도 평가나
threshold 확정이 아니다. 전체를 탐색했으므로 이후 분할을 완전히 미관찰된
외부 검증으로 설명하지 않는다. 화자 독립성과 연속 VA 정답은 여전히 미확보다.

```powershell
python "fine tuning/review_va_results.py"
```

이 분석에는 numpy, pandas, scipy, matplotlib가 필요하다. 원본 결과는 보존한다.

## VA 변화량 기반 표시 갱신 실험 (2026-10-15)

사용자가 제안한 previous VA 대비 변화량 갱신을 검토하고
`relative_va_refresh.py`에 실험용 상태 머신 및 시간순 JSONL replay를 구현했다.
설문 중심점은 유지하고, 마지막 표시 갱신 VA 대비 누적 이동·전환쌍 거리 정규화·
경계 여유·시간/관측 수 기반 지속 조건을 결합한다. 변화량만으로 감정 종류를
결정하지 않으며 보정되지 않은 원시 audEERING 점수를 입력으로 받지 않는다.

[검토 근거·알고리즘·실행 방법·합성 비교](results/relative-refresh/README.md)를
기록했다. 18개 공학 테스트 및 5개 합성 시나리오를 통과했지만 실제 감정 전환
정확도나 DHH 사용성을 검증한 것은 아니다. 기존 live 모델은 VA를 제공하지
않으므로 운영 경로는 그대로이며, 임의 좌표 변환이나 전체 CSV의 가짜 시간순
평가를 추가하지 않았다. 실제 시간순 자료와 좌표 보정 후 적용 여부를 평가한다.

```powershell
python "fine tuning/test_relative_va_refresh.py" -v
python "fine tuning/check_relative_va_refresh.py"
```

## 실제 녹음의 원시 VA 시간 그래프

`plot_temporal_va.py`는 `data/audio/speech_full.wav`를 실제 헤더 형식(MP3)으로
디코딩하고 mono/16kHz로 변환한 뒤 frozen audEERING 모델로 분석한다.
기본값은 최근 3초 창·1초 간격이다. 각 예측은 창의 **끝 시각**에 표시한다.
창 단위 정규화와 원래 회귀 출력 순서 A/D/V를 유지하며 원시 V/A를
설문 좌표로 변환하거나 emoji로 분류하지 않는다. 무음·음성 외 소리의 모델
출력을 감정으로 단정하지 않도록 RMS와 명시적 오류 상태도 저장한다.

기존 `results/cpu-pilot/model_snapshot.json`의 로컬 체크포인트를 사용하므로
모델 다운로드나 STT 재실행은 없다. 다음 명령은 저장소 루트 기준이다.

```powershell
# 첫 30초 동작 확인 (이후 전체 실행에서 캐시 재사용)
.\.venv\Scripts\python.exe "fine tuning/plot_temporal_va.py" --until 30
# 전체 실행; 중단 후 같은 명령으로 재개 가능
.\.venv\Scripts\python.exe "fine tuning/plot_temporal_va.py"
# 추론 없이 현재 저장된 값으로 그래프 재생성
.\.venv\Scripts\python.exe "fine tuning/plot_temporal_va.py" --plot-only
```

`results/speech-full-va/`의 `raw_va_time.png`는 V/A/RMS 그래프,
`raw_va_time.html`은 그래프 클릭으로 원본 음성을 탐색하는 독립 시각화다.
HTML은 원본 오디오의 상대 경로를 참조한다. `raw_va_windows.csv/jsonl`은
구간별 원시값, `manifest.json`은 원본/모델/설정 해시, SQLite는 창별 캐시다.
`summary.json`의 `complete`와 `observed_until_seconds`로 미리보기와 전체
완료를 구분한다. 값이 같더라도 겹치는 창은 독립 표본으로 세지 않는다.

기본 CPU 실행이며 `--device cuda` 또는 `--device auto`를 명시할 수 있다.
PNG 생성에는 matplotlib가 필요하다. 해당 추론 환경에 matplotlib가 없으면
CSV·HTML은 저장하고 PNG 생성만 생략한다. matplotlib가 설치된 Python에서
`python "fine tuning/plot_temporal_va.py" --plot-only`를 실행하면 모델 로딩이나
오디오 재디코딩 없이 저장된 SQLite 결과로 PNG를 만들 수 있다.
파일·모델·분석 설정이 달라지면 같은 캐시를 혼용하지 않는다. 단순 그래프
생성은 감정 정확도·동일 화자 여부·실시간 처리 속도 검증이 아니다.

Run the local combination analysis:

```powershell
.venv/Scripts/python.exe "fine tuning/analyze_all_years.py" --dataset C:/Users/mnjoo/Desktop/VOVI/emotion-dataset
```

`results/<year>/annotation_composition.json` has all-CSV and matched-audio denominators,
all exact vote patterns, tie counts and single-emotion/neutral vote ratios.
`annotation_records.jsonl` retains five labels, five rated intensities, seven vote
fractions, agreement and ambiguity. `composition_summary.csv` summarizes groups.

`results/annotation_summary.md` compares all three years; per-year subfolders
retain the detailed reports. `results/all_years_composition.json` and
`results/all_years_records.jsonl` contain the combined analysis with dataset IDs.
The old root `annotation_composition.json`, `annotation_records.jsonl` and
`composition_summary.csv` remain the historical fourth-year analysis.
For one year, use `annotations.py --dataset <root> --csv <year>.csv --output <folder>`.
Audio lookup is recursive inside that year's folder, including the nested
fifth-year WAV folder with its garbled name. No dataset files are modified.

## 이전 VA 추출·보정 진행 계획 (역사 기록)

모든 후속 실험·산출물은 이 `fine tuning` 폴더에서 관리한다.

1. 4차년도·5차년도·5차년도_2차 각각에 대해 평가자 1~5번 감정과
   감정세기 응답을 보존하고 조합 비율·동률·음성 연결 여부를 분석한다.
   여기서 1~5번은 다섯 평가자의 응답 열이며, 감정 종류를 다섯 개로 제한하지 않는다.
2. Colab notebook의 G4 GPU에서 frozen audEERING wav2vec2 모델로
   연결 가능한 모든 음성의 V/A를 추출한다. 복합 감정도 추출 대상이다.
   한 음성의 VA를 다섯 응답에 연결하며, 다섯 번의 독립적인 VA 측정으로 세지 않는다.
3. Angry 5표와 Angry 3표 + Neutral 2표 등 조합을 별도 저장한다.
   응답 비율은 지지도, 0/1/2 감정세기는 별도 순서척도, VA는 모델 예측값으로 구분한다.
   5표가 더 강하다는 가설은 평가 세기와 추출된 VA 분포로 검증한다.
4. 단일 비중립 감정 + Neutral 및 만장일치 집단부터 초기 threshold를
   개발 데이터에서 추정한다. Neutral 4표 + Angry 1표는 다수결 Neutral을 유지한다.
   복합 비중립 감정·동률 발화는 초기 경계 추정에서 별도 관리하되 삭제하지 않는다.
5. threshold를 고정한 별도 테스트에서 전체·연도별·감정별·복합 감정별 성능을
   확인하고, 이후 설문 prototype과 보정 VA를 연결해 emoji 구조를 재설계한다.

위 목록은 VA 추출 당시의 계획이다. 최신 실행은 문서 상단의 7감정 soft-label
계획을 따른다. 범주형 감정 라벨만으로 연속 VA 정답이 생기지 않으므로,
현재는 감정 응답 분포를 정답으로 작은 head를 학습한다. 연구 근거와 연도별 세기 비교는
[응답 조합 결과](results/annotation_summary.md)에 기록한다.

## 연구 참고문헌

Troiano, E., Padó, S., & Klinger, R. (2021). *Emotion Ratings: How Intensity,
Annotation Confidence and Agreements are Entangled*. Proceedings of the
Eleventh Workshop on Computational Approaches to Subjectivity, Sentiment and
Social Media Analysis (WASSA), pp. 40–49. Association for Computational Linguistics.
[ACL Anthology](https://aclanthology.org/2021.wassa-1.5/) ·
[논문 PDF](https://aclanthology.org/2021.wassa-1.5.pdf)

이 연구는 영어 텍스트 감정 평가에서 평가자의 확신이 평가자 간 불일치와
관련되고, 확신이 감정 강도와도 상관관계를 보인다고 보고한다. 따라서
응답 합의도와 감정 세기의 관계를 검토하는 근거로 참고한다. 다만 합의도가
감정 세기와 동일하다는 증거나 한국어 음성에 대한 검증은 아니다.
우리 데이터에서는 응답 지지도, 평가자가 매긴 0/1/2 세기, 모델의 VA 예측을
별도로 보존하고 그 관계를 검증한다.

**현재 `va_extraction_g4_google_drive.ipynb`와 `va_extraction_g4_local.ipynb`는
세 연차를 순차 처리한다.** 연차별로 CSV 하나와 WAV 하위 폴더를 묶고 결과·
캐시를 분리한다. 감정 라벨은 내장된 분석 코드에서 `strip().lower()`로 통일한다.
이 설명은 두 노트북 기준이며, 기존 루트 Python 스크립트와 옛 노트북이
자동으로 동기화되어 있다고 가정하지 않는다.

## 로컬 CPU pilot

GPU 업로드·런타임 문제가 있을 때의 대안 검토를 위해 `cpu_pilot.py`를 추가했다.
세 연도의 연결 가능한 음성을 길이 5분위로 나누고 각 구간에서 4개씩
총 60개를 고정 seed로 선정한다. 연도별 최장 발화 3개는 별도 진단으로 추가하고
전체 예상 시간의 가중 평균에는 포함하지 않는다. 원본 전체 발화를 float32,
batch 1로 추론하며, 같은 audEERING 체크포인트와 전처리를 사용한다.
4·8·12스레드를 중간 길이 발화에서 비교한 뒤 가장 빠른 설정으로 측정한다.

```powershell
.venv/Scripts/python.exe "fine tuning/cpu_pilot.py" --dataset C:/Users/mnjoo/Desktop/VOVI/emotion-dataset --prepare-model
.venv/Scripts/python.exe "fine tuning/cpu_pilot.py" --dataset C:/Users/mnjoo/Desktop/VOVI/emotion-dataset
```

첫 명령은 공식 safetensors 체크포인트를 로컬에 다운로드하고 revision을
기록한다. 두 번째 명령은 CPU에서만 실행한다. 결과는
[CPU pilot 보고서](results/cpu-pilot/cpu_pilot_summary.md),
`cpu_pilot_summary.json`, `sample_manifest.json`, `measurements.jsonl`에 저장한다.
표본별 VA와 처리 시간을 남기되 전체 데이터 추출 완료로 취급하지 않는다.
전체 시간 추정에는 오디오 읽기·리샘플링·정규화·추론이 포함되며, 다운로드,
초기화, 전체 결과 export 및 SQLite 저장 비용은 제외된다. 표본 bootstrap
범위는 발열·백그라운드 작업 등 장시간 실행의 변동을 모두 반영하지 않는다.
기존 G4 extractor는 계속 GPU를 요구한다. 전체 CPU 추출에는 별도의 device
옵션·다중 연도 지원·재개 처리가 필요하다.

The five exclusive groups are: Neutral only; unanimous one nonneutral emotion;
one nonneutral emotion + Neutral; multiple nonneutral emotions with Neutral;
multiple nonneutral emotions without Neutral. Distinguish all-label top ties,
top ties between nonneutral emotions, and any ties among nonneutral counts when
Neutral itself dominates. Do not exclude records from VA extraction: mark mixed
records and optionally exclude them only from initial clean-boundary analysis.

Angry 5 and Angry 3 + Neutral 2 have support fractions 1.0 and 0.6. **Agreement
is not demonstrated emotion intensity.** Their separately rated 0/1/2 intensity
and extracted VA must be compared before describing one as stronger. Keep both
metrics, without calling vote fractions VA truth. Neutral 4 + Angry 1 remains
majority Neutral with minor Angry support, not automatically weak Angry truth.

For G4, use `va_extraction_g4_google_drive.ipynb`. Upload the three year-named
ZIP/CSV pairs to `MyDrive/0_VOVI/emotion-dataset`. The notebook mounts Drive,
extracts WAVs into separate `/content/vovi-emotion-datasets/<year>` folders,
and saves outputs/cache to `MyDrive/0_VOVI/fine tuning/va-g4/<year>`.
`DATASET_NAMES` selects the years. No source upload is needed: scripts are embedded.
VS Code Colab also offers `Colab: Mount Google Drive to Server...`.

`va_extraction_g4_local.ipynb` uses the same bundled analysis/inference scripts
with local extracted WAV folders. Configure `DATASET_BASE` and `OUTPUT_BASE`
(or `VOVI_DATASET_ROOT`/`VOVI_OUTPUT_ROOT`). Setup copies each sibling CSV into
its year folder without changing the source CSV. Its default results are under
`results/va-local/<year>`. It retains the G4 GPU requirement. Local Windows files
are not automatically visible to a remote Colab kernel. Saved outputs and the
downloaded Drive result files now provide evidence of the completed G4 run.

The extractor pins the model revision and input CSV SHA, uses official trained
regression architecture with strict checkpoint loading, 16kHz mono resampling,
full-recording float32 inference, and a transactional SQLite resume cache. It
requires CUDA/G4 and never falls back to CPU or silently clips VA to [0,1]. Every
audio is inferred once; its VA is joined to each annotator's label. Five exported
rows for one recording are not five independent measurements. Missing audio and
errors remain explicit. No five-class or majority-only replacement is performed.

Official model: https://huggingface.co/audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim
Outputs: arousal, dominance, valence, approximately [0,1]; regression scores are
not confidence probabilities. English MSP-Podcast training, research/noncommercial
CC BY-NC-SA 4.0. Korean accuracy remains unmeasured for this provider. Full G4
inference has completed; exported model-only inference times do not measure
end-to-end ZIP extraction, I/O, model startup, checkpoint and export wall time.

After extraction compare clean single-emotion groups by vote count, separately
rated intensities, and actual V/A distributions. Keep mixed-emotion groups for
diagnostics and later soft-target experiments. Freeze a defensible development/
test protocol before threshold selection; speaker/session IDs remain unavailable.
Survey emoji positions are prototypes, not utterance targets or existing
classification boundaries. The eight-emoji design is confirmed; fitted thresholds remain pending.

```powershell
.venv/Scripts/python.exe "fine tuning/test_annotations.py"
.venv/Scripts/python.exe "fine tuning/build_notebook.py"
```
