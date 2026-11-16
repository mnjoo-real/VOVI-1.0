# 음성 VA 구분력·설문 척도 진단

## 기존 분할에서의 구분력

| 입력/모델 | Test soft CE ↓ | Brier ↓ | 다수결 macro-F1 ↑ | UAR ↑ |
|---|---:|---:|---:|---:|
| global_train_prior | 1.6770 | 0.4328 | 0.0849 | 0.1429 |
| year_train_prior | 1.5528 | 0.3907 | 0.1558 | 0.2261 |
| saved_va_mlp16 | 1.6242 | 0.4070 | 0.1291 | 0.1700 |
| saved_embedding_mlp64 | 1.1998 | 0.2318 | 0.6414 | 0.6109 |
| saved_embedding_va_mlp64 | 1.2052 | 0.2333 | 0.6439 | 0.6075 |

Train VA 분산 중 soft 감정 간 평균 차이가 설명하는 비율: [2.25, 8.4]% (V, A). 개별 평가자의 감정 선택과 VA가 얼마나 연결되는지 나타내는 기술통계이며 모델 성능의 상한은 아니다.

## 중립 기준 보정 민감도

설문 😐와 음성 neutral 감정을 공통 기준이라고 가정하고 train 음성만으로 보정을 계산했다. 설문은 사람별 반복 평균 40개, 음성은 soft 가중 음성 분포다. 두 산포는 서로 다른 관측 단위이므로 SD 정렬은 검증된 보정이 아니다.

| 시나리오 | V scale / offset | A scale / offset | W2 최고 emoji 종류 수 |
|---|---:|---:|---:|
| identity | 1.0000 / 0.0000 | 1.0000 / 0.0000 | 2 |
| neutral_translation | 1.0000 / 0.0363 | 1.0000 / 0.0258 | 1 |
| neutral_marginal_affine | 1.0029 / 0.0351 | 0.8840 / 0.0719 | 1 |

## 판단과 다음 단계

- 중립 평행이동과 축별 SD 정렬 모두 W2 최고 후보가 7감정 전부 😐로 집중됐다. 시험한 단순 보정에서는 이모지 구분 문제가 해소되지 않았다.
- 음성을 보지 않고 연차별 감정 빈도만 출력한 기준선의 soft CE 1.5528이 VA 모델 1.6242보다 낮았다. 현재 VA 경로의 효과를 해석할 때 연차별 표본 구성을 반드시 고려해야 한다.
- 현재 모델의 VA 두 값은 감정 구분 정보가 제한적이다. 기존 embedding head는 같은 내부 분할에서 훨씬 높은 구분력을 보였다. 이미 저장된 결과를 재사용했으며 새 모델을 학습하거나 test로 선택하지 않았다.
- 연차별 prior를 기준선에 추가했다. 연차는 배포 입력으로 제안한 것이 아니라 데이터 구성으로 얻는 성능을 확인하는 진단이다. 연차별 결과는 existing_split_metrics.csv에 있다.
- 평행 이동·축별 확대는 좌표 범위와 이모지 순위를 바꿀 수 있지만, 원래 VA의 감정 구분 정보를 추가하지 않는다. 한 중립점만으로 전체 공간의 방향·기울기·비선형 관계를 식별할 수 없다.
- 따라서 현재 자료만으로 학습한 보정을 운영에 채택하지 않는다. 기존 soft 감정 head의 개선과 연속 VA 보정을 구분해서 진행한다.
- 연속 VA 경로를 검증하려면 동일 음성을 사람들이 설문과 같은 VA 척도·설명·기준으로 평가해야 한다. 원래 음성의 감정 이름만으로 임의의 VA 정답을 만들지 않는다.
- 사람 VA 수집 시 연차·감정·합의도·모델 VA 범위를 층화하고 소수 감정도 포함한다. 반복 음성과 다중 평가자로 반복성·평가자 차이를 측정한다. 화자/세션 정보가 확보되면 그룹 단위로 calibration train/dev와 최종 holdout을 분리한다. 정해진 표본 수를 근거 없이 충분하다고 보장하지 않고 pilot으로 산포와 비용을 먼저 확인한다.
- 대응 자료 확보 후 identity·중립 평행이동·2D affine ridge를 사전 정의한 기준선으로 비교한다. 정규화/회귀 계수는 calibration train에서만 학습하고 dev에서 선택한다. 최종 holdout에서 V/A MAE·CCC·축별 기울기/편향 및 구간 포함률을 평가한다.
- 최종 목표가 emoji 선택이면 동일 음성–emoji 적합도 평가도 필요하다. VA 보정 성능만으로 emoji 정확도를 주장하지 않는다. 실제 평가 수집은 기존 보류 상태를 유지하며 이번 작업에서는 수행하지 않았다.

## 파일

existing_split_metrics.csv, variance_decomposition.json, train_pairwise_separation.csv, neutral_anchor_sensitivity.json, neutral_anchor_scores.csv, neutral_anchor_best.csv, audio_separation.png, manifest.json.

실행: NumPy·Matplotlib 환경에서 `python "fine tuning/diagnose_va_scale.py"`. 기존 결과 폴더가 있으면 덮어쓰지 않는다.
