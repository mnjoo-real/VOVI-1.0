# 4명 이상 동의: 복합 비중립 감정 제외/포함 비교

Frozen embedding → 새 MLP64 head를 감정 균형 soft-label loss로 학습했다. 원래 4:1 타깃을 보존했다. 두 버전의 비교는 같은 test 집단 안에서 수행한다.

- exclude_mixed: 만장일치 + 4명 동의 중 비중립 감정 종류가 하나 이하. Angry4+Sadness1 제외, Angry4+Neutral1 및 Neutral4+Angry1 포함.
- include_mixed: 만장일치 + 모든 4명 동의 조합.
- 각 버전 train의 다수결 감정별 샘플 가중치로 7집단의 loss 기여를 1/7로 맞췄다. 원래 soft label을 유지하므로 타깃 득표량 자체가 정확히 1/7인 것은 아니다.
- 스케일러는 버전별 해당 train만 사용한다. 공통 inclusive 4명 이상 dev에서 동일한 균형 soft CE로 checkpoint를 선택한 후 test를 평가했다.

| label | 제외 train | 포함 train | 제외 전체 | 포함 전체 |
|---|---:|---:|---:|---:|
| happiness | 1506 | 1730 | 2142 | 2467 |
| angry | 1967 | 3404 | 2772 | 4868 |
| disgust | 627 | 1014 | 872 | 1431 |
| fear | 542 | 1176 | 777 | 1670 |
| neutral | 1537 | 1537 | 2173 | 2173 |
| sadness | 7085 | 8451 | 10049 | 12041 |
| surprise | 82 | 203 | 117 | 279 |

## full_test (n=6585)

| 모델 | soft CE ↓ | Brier ↓ | majority macro-F1 ↑ | UAR ↑ |
|---|---:|---:|---:|---:|
| exclude_mixed | 1.5674 | 0.3329 | 0.5752 | 0.6044 |
| include_mixed | 1.4107 | 0.2931 | 0.6245 | 0.6530 |
| existing_all_softlabel | 1.1998 | 0.2318 | 0.6414 | 0.6109 |
| previous_unanimous_balanced | 1.7882 | 0.3773 | 0.5638 | 0.5798 |

## unanimous_test (n=2011)

| 모델 | soft CE ↓ | Brier ↓ | majority macro-F1 ↑ | UAR ↑ |
|---|---:|---:|---:|---:|
| exclude_mixed | 0.6803 | 0.3124 | 0.6810 | 0.7840 |
| include_mixed | 0.6154 | 0.2852 | 0.7487 | 0.8407 |
| existing_all_softlabel | 0.5511 | 0.2501 | 0.7714 | 0.7835 |
| previous_unanimous_balanced | 0.6579 | 0.3023 | 0.6699 | 0.7466 |

## exclude_mixed_test (n=2764)

| 모델 | soft CE ↓ | Brier ↓ | majority macro-F1 ↑ | UAR ↑ |
|---|---:|---:|---:|---:|
| exclude_mixed | 0.8826 | 0.3146 | 0.6583 | 0.7377 |
| include_mixed | 0.8115 | 0.2884 | 0.7038 | 0.7720 |
| existing_all_softlabel | 0.7093 | 0.2476 | 0.7429 | 0.7350 |
| previous_unanimous_balanced | 0.9295 | 0.3196 | 0.6481 | 0.7052 |

## include_mixed_test (n=3661)

| 모델 | soft CE ↓ | Brier ↓ | majority macro-F1 ↑ | UAR ↑ |
|---|---:|---:|---:|---:|
| exclude_mixed | 1.0699 | 0.3293 | 0.6434 | 0.6969 |
| include_mixed | 0.9422 | 0.2893 | 0.7052 | 0.7526 |
| existing_all_softlabel | 0.8342 | 0.2504 | 0.7237 | 0.7083 |
| previous_unanimous_balanced | 1.1412 | 0.3391 | 0.6457 | 0.6803 |

## 결과 해석

복합 비중립 감정을 포함한 버전은 제외한 버전보다 모든 공통 test 집단에서 macro-F1이 높았다. 전체 test에서 포함 버전은 기존 모델보다 macro-F1은 낮고 soft CE는 높았지만 UAR은 높았다. 하나의 seed와 이미 탐색한 내부 test 결과로 확정적 우열을 주장하지 않는다.

이전 만장일치 실험과는 학습 모집단뿐 아니라 soft 타깃 및 checkpoint 선택 dev 집단도 다르므로 변화의 원인을 데이터 추가 하나로 단정하지 않는다. 이번 두 버전은 공통 dev 집단과 선택 규칙을 사용했다.

## 한계 및 파일

- Previously examined exploratory internal split; not independent external evaluation.
- Speaker/session independence unknown; rare emotion and year imbalance remain.
- Balanced objective changes training prior; softmax is not calibrated annotator disagreement.
- One seed, no test-based parameter changes or deployment.

전체 test의 hard 지표는 3표 이상 다수결 5,481개에 대한 값이고 soft 지표는 6,585개 전체다. 4명 이상 및 만장일치 test 표는 해당 subset 전체에 대한 값이다.

새 모델은 exclude_mixed.pt / include_mixed.pt. mean/scale, label 순서와 split SHA를 포함한다. 기존 checkpoint와 배포 설정은 변경하지 않았다.

protocol.json, selection_before_test.json, *_subset_manifest.jsonl, learning_curves.csv, per_class_metrics.csv, stratified_metrics.csv, test_predictions.csv, summary.json을 보존했다.

재현: 프로젝트 루트에서 `.venv/Scripts/python.exe "fine tuning/train_four_vote_versions.py"`. 기존 결과 폴더에는 덮어쓰지 않는다.
