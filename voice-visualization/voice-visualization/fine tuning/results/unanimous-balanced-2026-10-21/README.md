# 만장일치·감정 균형 embedding 학습

고정 encoder의 기존 1024차원 embedding으로 새 MLP64 head를 학습했다. 기존 분할을 유지하고 5명 만장일치 음성만 train/dev에 사용했다. 기존 모델은 변경하지 않았다.

균형 모델은 각 감정의 평균 loss를 1/7씩 반영한다. 데이터 삭제·합성·test 복제 없이 학습 목표에서만 균형을 맞췄다. 같은 만장일치 자료를 가중치 없이 학습한 대조군도 포함했다. 두 새 모델은 동일 초기값·구조·scaler와 dev macro CE 선택 규칙을 사용한다.

| label | train | dev | test | 균형 train weight |
|---|---:|---:|---:|---:|
| happiness | 953 | 203 | 207 | 1.442 |
| angry | 1683 | 336 | 346 | 0.816 |
| disgust | 532 | 105 | 109 | 2.582 |
| fear | 472 | 109 | 97 | 2.911 |
| neutral | 390 | 75 | 87 | 3.523 |
| sadness | 5558 | 1155 | 1157 | 0.247 |
| surprise | 29 | 10 | 8 | 47.374 |

## unanimous_test

| 모델 | CE ↓ | Brier ↓ | majority macro-F1 ↑ | UAR ↑ |
|---|---:|---:|---:|---:|
| unanimous_unweighted | 0.4919 | 0.2298 | 0.6813 | 0.6645 |
| unanimous_balanced | 0.6579 | 0.3023 | 0.6699 | 0.7466 |
| existing_all_softlabel_head | 0.5511 | 0.2501 | 0.7714 | 0.7835 |

## full_test

| 모델 | CE ↓ | Brier ↓ | majority macro-F1 ↑ | UAR ↑ |
|---|---:|---:|---:|---:|
| unanimous_unweighted | 1.7377 | 0.3587 | 0.5083 | 0.4957 |
| unanimous_balanced | 1.7882 | 0.3773 | 0.5638 | 0.5798 |
| existing_all_softlabel_head | 1.1998 | 0.2318 | 0.6414 | 0.6109 |

## 한계

- Exploratory internal split; previously examined test; no speaker-independent or external-validation claim.
- Unanimous subset changes population and has very few surprise samples.
- Class balancing changes training prior; output probabilities are not calibrated natural-prevalence soft labels.
- Unanimous targets are one-hot, not annotator-disagreement targets.
- Existing model and production configuration remain unchanged.

만장일치 test와 전체 test는 서로 다른 모집단이다. 모델 간 비교는 같은 표 안에서 한다. 전체 test의 hard 지표는 3표 이상 다수결 집단, soft 지표는 전체 평가자 분포 기준이다. 만장일치 loss는 일반적인 hard cross-entropy와 같다.

새 모델: unanimous_balanced.pt. 전처리 mean/scale과 label 순서는 checkpoint에 포함돼 있다. 배포 설정은 자동 변경하지 않았다. CPU 실행이며 encoder 재추론/재학습은 없다.

재현: 프로젝트 루트에서 `.venv/Scripts/python.exe "fine tuning/train_unanimous_balanced.py"`. 기존 완료 폴더가 있으면 덮어쓰지 않는다.

## 결과 해석

균형 학습은 같은 만장일치 비균형 모델보다 전체 test macro-F1을 0.5083에서 0.5638로 높였다. 그러나 기존 전체 soft-label 모델의 0.6414에는 미치지 못했다. 만장일치 test에서는 균형 학습이 UAR을 0.6645에서 0.7466으로 높였지만 macro-F1은 0.6813에서 0.6699로 낮아졌다. 한 번의 seed로 수행한 탐색적 비교이므로 안정적인 개선으로 일반화하지 않는다.

만장일치만 사용하면 모호한 음성과 평가자 분포 학습 기회를 잃는다. 기존 모델을 대체할 근거는 확보되지 않았다. 감정별 세부 지표는 per_class_metrics.csv에 있다.
