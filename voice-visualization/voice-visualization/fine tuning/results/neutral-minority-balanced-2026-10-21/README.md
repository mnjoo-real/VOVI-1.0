# 중립 4명 조합 제외: 7감정 균형 학습

모든 만장일치(중립5 포함)와 비중립4+중립1만 포함한다. 중립4+비중립1 및 서로 다른 비중립 감정의 4:1은 제외했다. 기존 7출력 구조와 원래 0.8/0.2 soft label을 유지했다.

감정별 균형 가중치는 train의 다수결 감정 빈도로 계산했다. 선택된 train에서만 scaler를 계산하고, 이전 두 버전과 동일한 inclusive 4명 이상 dev 집단·균형 soft CE로 checkpoint를 선택했다.

| label | train | dev (선별 집단) | test (선별 집단) |
|---|---:|---:|---:|
| happiness | 1506 | 320 | 316 |
| angry | 1967 | 395 | 410 |
| disgust | 627 | 126 | 119 |
| fear | 542 | 124 | 111 |
| neutral | 390 | 75 | 87 |
| sadness | 7085 | 1485 | 1479 |
| surprise | 82 | 20 | 15 |

## full_test (n=6585)

| 모델 | soft CE ↓ | Brier ↓ | majority macro-F1 ↑ | UAR ↑ |
|---|---:|---:|---:|---:|
| neutral_minority_only | 1.6500 | 0.3543 | 0.5617 | 0.6001 |
| existing_all_softlabel | 1.1998 | 0.2318 | 0.6414 | 0.6109 |
| previous_unanimous_balanced | 1.7882 | 0.3773 | 0.5638 | 0.5798 |
| previous_exclude_mixed | 1.5674 | 0.3329 | 0.5752 | 0.6044 |
| previous_include_mixed | 1.4107 | 0.2931 | 0.6245 | 0.6530 |

## unanimous_test (n=2011)

| 모델 | soft CE ↓ | Brier ↓ | majority macro-F1 ↑ | UAR ↑ |
|---|---:|---:|---:|---:|
| neutral_minority_only | 0.7229 | 0.3301 | 0.6498 | 0.7715 |
| existing_all_softlabel | 0.5511 | 0.2501 | 0.7714 | 0.7835 |
| previous_unanimous_balanced | 0.6579 | 0.3023 | 0.6699 | 0.7466 |
| previous_exclude_mixed | 0.6803 | 0.3124 | 0.6810 | 0.7840 |
| previous_include_mixed | 0.6154 | 0.2852 | 0.7487 | 0.8407 |

## exclude_mixed_test (n=2764)

| 모델 | soft CE ↓ | Brier ↓ | majority macro-F1 ↑ | UAR ↑ |
|---|---:|---:|---:|---:|
| neutral_minority_only | 0.9388 | 0.3348 | 0.6306 | 0.7280 |
| existing_all_softlabel | 0.7093 | 0.2476 | 0.7429 | 0.7350 |
| previous_unanimous_balanced | 0.9295 | 0.3196 | 0.6481 | 0.7052 |
| previous_exclude_mixed | 0.8826 | 0.3146 | 0.6583 | 0.7377 |
| previous_include_mixed | 0.8115 | 0.2884 | 0.7038 | 0.7720 |

## include_mixed_test (n=3661)

| 모델 | soft CE ↓ | Brier ↓ | majority macro-F1 ↑ | UAR ↑ |
|---|---:|---:|---:|---:|
| neutral_minority_only | 1.1279 | 0.3476 | 0.6279 | 0.6927 |
| existing_all_softlabel | 0.8342 | 0.2504 | 0.7237 | 0.7083 |
| previous_unanimous_balanced | 1.1412 | 0.3391 | 0.6457 | 0.6803 |
| previous_exclude_mixed | 1.0699 | 0.3293 | 0.6434 | 0.6969 |
| previous_include_mixed | 0.9422 | 0.2893 | 0.7052 | 0.7526 |

## neutral_minority_only_test (n=2537)

| 모델 | soft CE ↓ | Brier ↓ | majority macro-F1 ↑ | UAR ↑ |
|---|---:|---:|---:|---:|
| neutral_minority_only | 0.9028 | 0.3393 | 0.6123 | 0.7401 |
| existing_all_softlabel | 0.6692 | 0.2466 | 0.7253 | 0.7467 |
| previous_unanimous_balanced | 0.8851 | 0.3213 | 0.6305 | 0.7151 |
| previous_exclude_mixed | 0.8519 | 0.3206 | 0.6415 | 0.7541 |
| previous_include_mixed | 0.7767 | 0.2920 | 0.6858 | 0.7832 |
## 결과 해석

중립4+비중립1을 추가로 제외한 새 모델의 전체 test macro-F1은 0.5617로 이전 제외 버전의 0.5752보다 낮았다. 기존 전체 soft-label 모델을 대체할 개선 근거는 확보되지 않았다.

이전 제외 버전과 비교하면 비중립 주감정별 학습 수는 같고 중립 주감정 학습 수만 1,537개에서 만장일치 390개로 줄었다. 같은 원본 분할·공통 dev·선택 기준·초기 seed·구조를 사용하되 train scaler와 균형 가중치는 다시 계산했다. 한 번의 seed 결과로 일반화하지 않는다.

## 한계 및 파일

- Previously examined exploratory internal split; not independent external evaluation.
- Speaker/session independence unknown; rare emotion and year imbalance remain.
- Balanced objective changes training prior; softmax is not calibrated annotator disagreement.
- One seed, no test-based parameter changes or deployment.

전체 test의 hard 지표는 3표 이상 다수결 5,481개에 대한 값이고 soft 지표는 6,585개 전체다. 4명 이상 및 만장일치 test 표는 해당 subset 전체에 대한 값이다.

새 모델: neutral_minority_only.pt. mean/scale, label 순서와 split SHA를 포함한다. 기존 checkpoint와 배포 설정은 변경하지 않았다.

protocol.json, selection_before_test.json, *_subset_manifest.jsonl, learning_curves.csv, per_class_metrics.csv, stratified_metrics.csv, test_predictions.csv, summary.json을 보존했다.

재현: 프로젝트 루트에서 `.venv/Scripts/python.exe "fine tuning/train_four_vote_versions.py" --neutral-minority-only`. 기존 결과 폴더에는 덮어쓰지 않는다.
