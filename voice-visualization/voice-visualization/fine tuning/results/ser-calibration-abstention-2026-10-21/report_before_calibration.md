# SER 데이터셋 조합·입력별 성능 비교

작성일: 2026-10-21. 미학습 VA-only·VA+Embedding 10개 모델을 추가 학습해 총 18개 실험을 비교한다. 이 문서 생성 단계에서는 저장 예측만 재집계했다. 배포 모델은 변경하지 않았다.

## 평가 기준

- 공통 test 원본은 6,585개다. 주 비교표의 hard 정답은 5명 중 3명 이상 동일 감정을 선택한 5,481개다. 나머지 1,104개에는 임의의 hard 정답을 부여하지 않았다.
- 모든 모델은 동일 음성 ID·동일 정답으로 비교했다. 예측은 7감정 확률 argmax이며 confidence 보류 기준은 적용하지 않았다. 배포에서 보류까지 적용한 성능은 아니다.
- 성능 지표 세트: **Weighted Accuracy (WA), Unweighted Accuracy (UA), Macro F1-Score, Weighted F1-Score, Confusion Matrix**. 수치 지표는 0–1 범위이며 표는 소수점 넷째 자리로 표시한다.
- **WA = 전체 정답 수 / 전체 평가 음성 수 = Σ(n_c/N) × Recall_c**. 일반 Accuracy와 같은 값이다. 학습 시 사용한 균형 가중치를 평가에 적용한 값이 아니다.
- **UA = (1/7) × Σ Recall_c**. 7감정의 Recall을 동일 비중으로 평균하며 UAR·balanced accuracy와 같다. WA는 빈도가 큰 감정의 영향을 더 받고 UA는 각 감정에 같은 비중을 준다.
- **Macro F1 = (1/7) × Σ F1_c**, **Weighted F1 = Σ(n_c/N) × F1_c**. n_c는 test의 실제 감정별 음성 수다. 예측하지 않은 감정의 precision은 0 처리했다. 모든 표에는 7감정이 존재한다.
- **Confusion Matrix: 행=실제 감정, 열=예측 감정**. 문서에는 공통 주 평가 집단의 원시 개수 행렬 18개를 수록하고, 그림에는 원시 개수와 실제 감정별 행 정규화 비율을 함께 표시한다. 모든 선별·연차별 집단의 행렬은 CSV에 보존했다.
- 기존 내부 분할은 이미 여러 차례 탐색했다. 화자/세션 독립성이 보장되지 않으며, 이 표를 독립 외부 검증 또는 test 기반 재튜닝의 근거로 해석하지 않는다.

## 학습 데이터 조합

| ID | 조건 | 정의 | train 음성 수 |
|---|---|---|---:|
| D0 | 전체 soft label | 전체 성공 음성; 합의도 필터·감정 균형 가중치 없음 | 30,805 |
| D1U | 만장일치·비균형 | 7감정 만장일치만; 균형 가중치 없음 | 9,617 |
| D1B | 만장일치·균형 | 7감정 만장일치만; 주감정별 균형 가중치 | 9,617 |
| D2 | 4명 이상·복합 비중립 제외 | 만장일치 + 비중립 종류 1개 이하인 4:1; 중립4+비중립1 포함 | 13,346 |
| D3 | 4명 이상·복합 비중립 포함 | 만장일치 + 모든 4:1 조합 | 17,515 |
| D4 | 중립4 조합 추가 제외 | 모든 만장일치(중립5 포함) + 비중립4+중립1만 | 12,199 |

D1U는 비균형 대조군이다. D1B·D2·D3·D4는 주감정별 loss 기여를 동일하게 맞췄다. D2·D3·D4는 원래 4:1 soft label을 보존했다. 만장일치 타깃은 one-hot이다. 균형 모델의 softmax를 자연 빈도에서 보정된 평가자 응답 확률로 간주하지 않는다.

VA-only는 frozen 모델의 V/A 2차원 → MLP16, Embedding은 frozen encoder의 1,024차원 → MLP64, VA+Embedding은 1,026차원 → MLP64다. Encoder는 재학습하지 않았다. 스케일러는 각 실험 train에서만 계산했다.

**6개 데이터 조합 × 3개 입력 유형 = 18개 항목의 학습과 평가를 모두 완료했다.** 추가 10개 모델은 해당 조합의 기존 Embedding 실험과 동일한 train ID·원래 soft label·균형 정책·dev 집단·선택 지표를 사용했다. VA-only는 MLP16/lr=0.01/최대300epoch/patience40, VA+Embedding은 MLP64/lr=0.0015/최대150epoch/patience20이다. 각 입력 유형의 기존 학습 스케줄을 유지했으므로 동일 용량·학습 예산으로 통제한 비교는 아니다. 추가 10개 checkpoint는 모두 test 추론 전에 선택을 고정했다.

## 주 비교: 공통 test 중 3명 이상 동의 (n=5,481)

| 조합 | 입력 | WA ↑ | UA ↑ | Macro F1-Score ↑ | Weighted F1-Score ↑ |
|---|---|---:|---:|---:|---:|
| D0 | VA-only | 0.4472 | 0.1700 | 0.1291 | 0.3175 |
| D0 | Embedding | 0.7006 | 0.6109 | 0.6414 | 0.6935 |
| D0 | VA+Embedding | 0.6990 | 0.6075 | 0.6439 | 0.6920 |
| D1U | VA-only | 0.4238 | 0.1771 | 0.1484 | 0.3350 |
| D1U | Embedding | 0.6446 | 0.4957 | 0.5083 | 0.6304 |
| D1U | VA+Embedding | 0.6426 | 0.4876 | 0.4969 | 0.6282 |
| D1B | VA-only | 0.2839 | 0.2005 | 0.1689 | 0.2885 |
| D1B | Embedding | 0.6220 | 0.5798 | 0.5638 | 0.6294 |
| D1B | VA+Embedding | 0.6269 | 0.5803 | 0.5661 | 0.6332 |
| D2 | VA-only | 0.3061 | 0.2075 | 0.1697 | 0.3006 |
| D2 | Embedding | 0.6232 | 0.6044 | 0.5752 | 0.6315 |
| D2 | VA+Embedding | 0.6307 | 0.6045 | 0.5816 | 0.6379 |
| D3 | VA-only | 0.3596 | 0.2101 | 0.1575 | 0.3065 |
| D3 | Embedding | 0.6648 | 0.6530 | 0.6245 | 0.6701 |
| D3 | VA+Embedding | 0.6701 | 0.6562 | 0.6300 | 0.6744 |
| D4 | VA-only | 0.2833 | 0.1875 | 0.1618 | 0.2861 |
| D4 | Embedding | 0.6127 | 0.6001 | 0.5617 | 0.6218 |
| D4 | VA+Embedding | 0.6154 | 0.5943 | 0.5648 | 0.6239 |

## 선별 집단: 만장일치 공통 test (n=2,011)

같은 표 안에서 모델을 비교한다. 선별 집단이 달라지는 표 사이의 수치 차이를 모델 개선으로 해석하지 않는다.

| 조합 | 입력 | WA ↑ | UA ↑ | Macro F1-Score ↑ | Weighted F1-Score ↑ |
|---|---|---:|---:|---:|---:|
| D0 | VA-only | 0.6101 | 0.1845 | 0.1627 | 0.5055 |
| D0 | Embedding | 0.8583 | 0.7835 | 0.7714 | 0.8570 |
| D0 | VA+Embedding | 0.8618 | 0.8001 | 0.8115 | 0.8601 |
| D1U | VA-only | 0.5714 | 0.1924 | 0.1754 | 0.5100 |
| D1U | Embedding | 0.8454 | 0.6645 | 0.6813 | 0.8430 |
| D1U | VA+Embedding | 0.8399 | 0.6610 | 0.6792 | 0.8374 |
| D1B | VA-only | 0.3565 | 0.2348 | 0.1732 | 0.3999 |
| D1B | Embedding | 0.7882 | 0.7466 | 0.6699 | 0.7984 |
| D1B | VA+Embedding | 0.8006 | 0.7516 | 0.6831 | 0.8090 |
| D2 | VA-only | 0.3744 | 0.2440 | 0.1885 | 0.4160 |
| D2 | Embedding | 0.7842 | 0.7840 | 0.6810 | 0.7951 |
| D2 | VA+Embedding | 0.7966 | 0.7875 | 0.6944 | 0.8058 |
| D3 | VA-only | 0.4978 | 0.2537 | 0.1886 | 0.4820 |
| D3 | Embedding | 0.8160 | 0.8407 | 0.7487 | 0.8239 |
| D3 | VA+Embedding | 0.8289 | 0.8516 | 0.7773 | 0.8351 |
| D4 | VA-only | 0.3148 | 0.2327 | 0.1779 | 0.3802 |
| D4 | Embedding | 0.7708 | 0.7715 | 0.6498 | 0.7840 |
| D4 | VA+Embedding | 0.7777 | 0.7458 | 0.6514 | 0.7895 |

## 선별 집단: 4명 이상·복합 비중립 제외 공통 test (n=2,764)

같은 표 안에서 모델을 비교한다. 선별 집단이 달라지는 표 사이의 수치 차이를 모델 개선으로 해석하지 않는다.

| 조합 | 입력 | WA ↑ | UA ↑ | Macro F1-Score ↑ | Weighted F1-Score ↑ |
|---|---|---:|---:|---:|---:|
| D0 | VA-only | 0.5611 | 0.1826 | 0.1529 | 0.4416 |
| D0 | Embedding | 0.8198 | 0.7350 | 0.7429 | 0.8177 |
| D0 | VA+Embedding | 0.8191 | 0.7407 | 0.7720 | 0.8164 |
| D1U | VA-only | 0.5275 | 0.1884 | 0.1659 | 0.4517 |
| D1U | Embedding | 0.7876 | 0.6221 | 0.6379 | 0.7839 |
| D1U | VA+Embedding | 0.7873 | 0.6218 | 0.6386 | 0.7839 |
| D1B | VA-only | 0.3513 | 0.2114 | 0.1748 | 0.3810 |
| D1B | Embedding | 0.7475 | 0.7052 | 0.6481 | 0.7574 |
| D1B | VA+Embedding | 0.7558 | 0.7145 | 0.6631 | 0.7646 |
| D2 | VA-only | 0.3770 | 0.2306 | 0.1924 | 0.3998 |
| D2 | Embedding | 0.7446 | 0.7377 | 0.6583 | 0.7551 |
| D2 | VA+Embedding | 0.7558 | 0.7423 | 0.6702 | 0.7648 |
| D3 | VA-only | 0.4645 | 0.2340 | 0.1796 | 0.4359 |
| D3 | Embedding | 0.7760 | 0.7720 | 0.7038 | 0.7842 |
| D3 | VA+Embedding | 0.7840 | 0.7872 | 0.7252 | 0.7906 |
| D4 | VA-only | 0.3300 | 0.2184 | 0.1844 | 0.3598 |
| D4 | Embedding | 0.7279 | 0.7280 | 0.6306 | 0.7404 |
| D4 | VA+Embedding | 0.7308 | 0.7108 | 0.6341 | 0.7426 |

## 선별 집단: 4명 이상·복합 비중립 포함 공통 test (n=3,661)

같은 표 안에서 모델을 비교한다. 선별 집단이 달라지는 표 사이의 수치 차이를 모델 개선으로 해석하지 않는다.

| 조합 | 입력 | WA ↑ | UA ↑ | Macro F1-Score ↑ | Weighted F1-Score ↑ |
|---|---|---:|---:|---:|---:|
| D0 | VA-only | 0.5138 | 0.1752 | 0.1436 | 0.3935 |
| D0 | Embedding | 0.7842 | 0.7083 | 0.7237 | 0.7803 |
| D0 | VA+Embedding | 0.7848 | 0.7138 | 0.7431 | 0.7807 |
| D1U | VA-only | 0.4873 | 0.1846 | 0.1609 | 0.4075 |
| D1U | Embedding | 0.7449 | 0.5710 | 0.5952 | 0.7371 |
| D1U | VA+Embedding | 0.7438 | 0.5683 | 0.5887 | 0.7360 |
| D1B | VA-only | 0.3076 | 0.2058 | 0.1664 | 0.3253 |
| D1B | Embedding | 0.7110 | 0.6803 | 0.6457 | 0.7184 |
| D1B | VA+Embedding | 0.7184 | 0.6842 | 0.6521 | 0.7248 |
| D2 | VA-only | 0.3308 | 0.2209 | 0.1756 | 0.3411 |
| D2 | Embedding | 0.7039 | 0.6969 | 0.6434 | 0.7125 |
| D2 | VA+Embedding | 0.7162 | 0.6986 | 0.6542 | 0.7234 |
| D3 | VA-only | 0.4160 | 0.2181 | 0.1686 | 0.3765 |
| D3 | Embedding | 0.7501 | 0.7526 | 0.7052 | 0.7557 |
| D3 | VA+Embedding | 0.7604 | 0.7703 | 0.7248 | 0.7651 |
| D4 | VA-only | 0.2915 | 0.2040 | 0.1659 | 0.3218 |
| D4 | Embedding | 0.6935 | 0.6927 | 0.6279 | 0.7034 |
| D4 | VA+Embedding | 0.6938 | 0.6810 | 0.6277 | 0.7029 |

## 선별 집단: 중립4 조합 제외 공통 test (n=2,537)

같은 표 안에서 모델을 비교한다. 선별 집단이 달라지는 표 사이의 수치 차이를 모델 개선으로 해석하지 않는다.

| 조합 | 입력 | WA ↑ | UA ↑ | Macro F1-Score ↑ | Weighted F1-Score ↑ |
|---|---|---:|---:|---:|---:|
| D0 | VA-only | 0.6114 | 0.1826 | 0.1601 | 0.5066 |
| D0 | Embedding | 0.8313 | 0.7467 | 0.7253 | 0.8342 |
| D0 | VA+Embedding | 0.8333 | 0.7532 | 0.7564 | 0.8357 |
| D1U | VA-only | 0.5708 | 0.1898 | 0.1707 | 0.5095 |
| D1U | Embedding | 0.8132 | 0.6355 | 0.6388 | 0.8135 |
| D1U | VA+Embedding | 0.8116 | 0.6362 | 0.6393 | 0.8117 |
| D1B | VA-only | 0.3622 | 0.2209 | 0.1694 | 0.4103 |
| D1B | Embedding | 0.7509 | 0.7151 | 0.6305 | 0.7663 |
| D1B | VA+Embedding | 0.7600 | 0.7268 | 0.6444 | 0.7739 |
| D2 | VA-only | 0.3827 | 0.2315 | 0.1831 | 0.4281 |
| D2 | Embedding | 0.7462 | 0.7541 | 0.6415 | 0.7644 |
| D2 | VA+Embedding | 0.7564 | 0.7552 | 0.6503 | 0.7722 |
| D3 | VA-only | 0.5053 | 0.2342 | 0.1882 | 0.4937 |
| D3 | Embedding | 0.7801 | 0.7832 | 0.6858 | 0.7945 |
| D3 | VA+Embedding | 0.7911 | 0.8034 | 0.7148 | 0.8037 |
| D4 | VA-only | 0.3051 | 0.2281 | 0.1688 | 0.3750 |
| D4 | Embedding | 0.7316 | 0.7401 | 0.6123 | 0.7512 |
| D4 | VA+Embedding | 0.7324 | 0.7178 | 0.6113 | 0.7514 |

## Confusion Matrix — 공통 test 중 3명 이상 동의 (n=5,481)

행은 실제 감정, 열은 예측 감정이다. 아래 표의 숫자는 음성 개수이며 각 행의 합은 해당 실제 감정의 support다. 그림의 각 셀은 개수와 행 정규화 백분율을 표시한다.

![혼동행렬: 개수 및 행 정규화 비율](<../fine tuning/results/ser-comparison-2026-10-21/confusion_matrices_primary.png>)

### D0 / VA-only

| 실제 \ 예측 | happiness | angry | disgust | fear | neutral | sadness | surprise |
|---|---:|---:|---:|---:|---:|---:|---:|
| happiness | 0 | 147 | 0 | 0 | 0 | 369 | 0 |
| angry | 0 | 252 | 0 | 0 | 0 | 793 | 0 |
| disgust | 0 | 66 | 0 | 0 | 0 | 249 | 0 |
| fear | 0 | 57 | 0 | 0 | 0 | 304 | 0 |
| neutral | 0 | 95 | 0 | 0 | 0 | 716 | 0 |
| sadness | 0 | 119 | 0 | 0 | 0 | 2199 | 0 |
| surprise | 0 | 28 | 0 | 0 | 0 | 87 | 0 |

### D0 / Embedding

| 실제 \ 예측 | happiness | angry | disgust | fear | neutral | sadness | surprise |
|---|---:|---:|---:|---:|---:|---:|---:|
| happiness | 341 | 31 | 12 | 11 | 57 | 56 | 8 |
| angry | 23 | 601 | 29 | 19 | 82 | 285 | 6 |
| disgust | 11 | 51 | 147 | 5 | 23 | 77 | 1 |
| fear | 8 | 41 | 4 | 195 | 12 | 101 | 0 |
| neutral | 47 | 57 | 14 | 20 | 481 | 181 | 11 |
| sadness | 38 | 118 | 10 | 26 | 113 | 2009 | 4 |
| surprise | 5 | 11 | 3 | 5 | 12 | 13 | 66 |

### D0 / VA+Embedding

| 실제 \ 예측 | happiness | angry | disgust | fear | neutral | sadness | surprise |
|---|---:|---:|---:|---:|---:|---:|---:|
| happiness | 350 | 34 | 10 | 3 | 57 | 57 | 5 |
| angry | 22 | 604 | 31 | 18 | 84 | 285 | 1 |
| disgust | 8 | 52 | 145 | 7 | 21 | 80 | 2 |
| fear | 8 | 37 | 7 | 190 | 15 | 103 | 1 |
| neutral | 42 | 62 | 14 | 21 | 479 | 186 | 7 |
| sadness | 46 | 126 | 11 | 26 | 109 | 1999 | 1 |
| surprise | 6 | 11 | 2 | 5 | 13 | 14 | 64 |

### D1U / VA-only

| 실제 \ 예측 | happiness | angry | disgust | fear | neutral | sadness | surprise |
|---|---:|---:|---:|---:|---:|---:|---:|
| happiness | 0 | 195 | 0 | 5 | 53 | 255 | 8 |
| angry | 2 | 334 | 0 | 13 | 79 | 597 | 20 |
| disgust | 0 | 83 | 0 | 4 | 32 | 182 | 14 |
| fear | 0 | 101 | 0 | 5 | 15 | 234 | 6 |
| neutral | 0 | 182 | 0 | 3 | 32 | 569 | 25 |
| sadness | 0 | 273 | 0 | 9 | 46 | 1949 | 41 |
| surprise | 1 | 48 | 0 | 1 | 8 | 54 | 3 |

### D1U / Embedding

| 실제 \ 예측 | happiness | angry | disgust | fear | neutral | sadness | surprise |
|---|---:|---:|---:|---:|---:|---:|---:|
| happiness | 376 | 53 | 9 | 5 | 23 | 50 | 0 |
| angry | 57 | 613 | 31 | 25 | 38 | 280 | 1 |
| disgust | 25 | 67 | 135 | 15 | 15 | 58 | 0 |
| fear | 19 | 56 | 13 | 151 | 6 | 116 | 0 |
| neutral | 106 | 113 | 16 | 23 | 334 | 218 | 1 |
| sadness | 93 | 161 | 32 | 45 | 70 | 1916 | 1 |
| surprise | 32 | 36 | 5 | 6 | 12 | 16 | 8 |

### D1U / VA+Embedding

| 실제 \ 예측 | happiness | angry | disgust | fear | neutral | sadness | surprise |
|---|---:|---:|---:|---:|---:|---:|---:|
| happiness | 366 | 54 | 12 | 5 | 28 | 51 | 0 |
| angry | 56 | 605 | 32 | 24 | 38 | 290 | 0 |
| disgust | 24 | 67 | 134 | 15 | 9 | 66 | 0 |
| fear | 23 | 53 | 13 | 150 | 8 | 113 | 1 |
| neutral | 101 | 118 | 14 | 18 | 351 | 208 | 1 |
| sadness | 92 | 171 | 40 | 35 | 67 | 1913 | 0 |
| surprise | 32 | 33 | 6 | 8 | 11 | 22 | 3 |

### D1B / VA-only

| 실제 \ 예측 | happiness | angry | disgust | fear | neutral | sadness | surprise |
|---|---:|---:|---:|---:|---:|---:|---:|
| happiness | 187 | 6 | 96 | 23 | 107 | 66 | 31 |
| angry | 345 | 12 | 147 | 57 | 217 | 190 | 77 |
| disgust | 81 | 0 | 62 | 26 | 67 | 58 | 21 |
| fear | 112 | 1 | 55 | 12 | 84 | 85 | 12 |
| neutral | 200 | 7 | 112 | 54 | 214 | 209 | 15 |
| sadness | 331 | 6 | 190 | 122 | 591 | 1060 | 18 |
| surprise | 45 | 0 | 12 | 8 | 26 | 15 | 9 |

### D1B / Embedding

| 실제 \ 예측 | happiness | angry | disgust | fear | neutral | sadness | surprise |
|---|---:|---:|---:|---:|---:|---:|---:|
| happiness | 384 | 49 | 18 | 10 | 37 | 18 | 0 |
| angry | 79 | 618 | 57 | 57 | 84 | 146 | 4 |
| disgust | 29 | 54 | 161 | 23 | 20 | 26 | 2 |
| fear | 24 | 49 | 21 | 196 | 11 | 59 | 1 |
| neutral | 93 | 103 | 23 | 33 | 474 | 80 | 5 |
| sadness | 152 | 229 | 114 | 108 | 178 | 1527 | 10 |
| surprise | 17 | 12 | 5 | 10 | 17 | 5 | 49 |

### D1B / VA+Embedding

| 실제 \ 예측 | happiness | angry | disgust | fear | neutral | sadness | surprise |
|---|---:|---:|---:|---:|---:|---:|---:|
| happiness | 388 | 50 | 13 | 7 | 41 | 16 | 1 |
| angry | 74 | 625 | 50 | 57 | 87 | 149 | 3 |
| disgust | 28 | 54 | 158 | 22 | 21 | 28 | 4 |
| fear | 22 | 50 | 19 | 197 | 16 | 55 | 2 |
| neutral | 88 | 104 | 20 | 30 | 479 | 87 | 3 |
| sadness | 152 | 238 | 97 | 106 | 171 | 1542 | 12 |
| surprise | 17 | 17 | 7 | 8 | 14 | 5 | 47 |

### D2 / VA-only

| 실제 \ 예측 | happiness | angry | disgust | fear | neutral | sadness | surprise |
|---|---:|---:|---:|---:|---:|---:|---:|
| happiness | 197 | 17 | 99 | 0 | 128 | 68 | 7 |
| angry | 360 | 22 | 177 | 0 | 264 | 200 | 22 |
| disgust | 85 | 8 | 74 | 0 | 81 | 64 | 3 |
| fear | 111 | 6 | 55 | 0 | 90 | 96 | 3 |
| neutral | 203 | 14 | 113 | 0 | 250 | 228 | 3 |
| sadness | 320 | 20 | 175 | 0 | 669 | 1133 | 1 |
| surprise | 47 | 4 | 13 | 0 | 31 | 18 | 2 |

### D2 / Embedding

| 실제 \ 예측 | happiness | angry | disgust | fear | neutral | sadness | surprise |
|---|---:|---:|---:|---:|---:|---:|---:|
| happiness | 396 | 34 | 14 | 8 | 49 | 11 | 4 |
| angry | 69 | 596 | 67 | 62 | 116 | 130 | 5 |
| disgust | 23 | 50 | 171 | 24 | 24 | 20 | 3 |
| fear | 20 | 45 | 20 | 200 | 19 | 53 | 4 |
| neutral | 90 | 66 | 27 | 28 | 517 | 79 | 4 |
| sadness | 140 | 214 | 129 | 136 | 208 | 1476 | 15 |
| surprise | 8 | 11 | 4 | 8 | 22 | 2 | 60 |

### D2 / VA+Embedding

| 실제 \ 예측 | happiness | angry | disgust | fear | neutral | sadness | surprise |
|---|---:|---:|---:|---:|---:|---:|---:|
| happiness | 395 | 42 | 8 | 10 | 46 | 13 | 2 |
| angry | 67 | 603 | 65 | 53 | 113 | 141 | 3 |
| disgust | 24 | 48 | 164 | 24 | 27 | 22 | 6 |
| fear | 18 | 45 | 21 | 206 | 16 | 55 | 0 |
| neutral | 86 | 66 | 28 | 33 | 510 | 81 | 7 |
| sadness | 145 | 223 | 107 | 119 | 192 | 1520 | 12 |
| surprise | 10 | 11 | 4 | 7 | 21 | 3 | 59 |

### D3 / VA-only

| 실제 \ 예측 | happiness | angry | disgust | fear | neutral | sadness | surprise |
|---|---:|---:|---:|---:|---:|---:|---:|
| happiness | 184 | 18 | 128 | 0 | 3 | 162 | 21 |
| angry | 334 | 29 | 230 | 0 | 8 | 396 | 48 |
| disgust | 85 | 2 | 96 | 0 | 2 | 120 | 10 |
| fear | 108 | 5 | 73 | 0 | 3 | 165 | 7 |
| neutral | 204 | 15 | 156 | 0 | 8 | 412 | 16 |
| sadness | 313 | 22 | 276 | 0 | 17 | 1647 | 43 |
| surprise | 44 | 2 | 22 | 0 | 3 | 37 | 7 |

### D3 / Embedding

| 실제 \ 예측 | happiness | angry | disgust | fear | neutral | sadness | surprise |
|---|---:|---:|---:|---:|---:|---:|---:|
| happiness | 397 | 37 | 12 | 7 | 45 | 13 | 5 |
| angry | 58 | 616 | 66 | 53 | 91 | 157 | 4 |
| disgust | 23 | 42 | 189 | 15 | 18 | 23 | 5 |
| fear | 14 | 29 | 23 | 234 | 12 | 48 | 1 |
| neutral | 80 | 69 | 29 | 35 | 499 | 88 | 11 |
| sadness | 106 | 194 | 92 | 105 | 174 | 1635 | 12 |
| surprise | 7 | 7 | 5 | 5 | 14 | 3 | 74 |

### D3 / VA+Embedding

| 실제 \ 예측 | happiness | angry | disgust | fear | neutral | sadness | surprise |
|---|---:|---:|---:|---:|---:|---:|---:|
| happiness | 397 | 32 | 11 | 6 | 46 | 20 | 4 |
| angry | 54 | 616 | 65 | 54 | 96 | 157 | 3 |
| disgust | 20 | 40 | 193 | 12 | 23 | 24 | 3 |
| fear | 10 | 33 | 14 | 237 | 13 | 53 | 1 |
| neutral | 76 | 71 | 26 | 37 | 489 | 96 | 16 |
| sadness | 101 | 191 | 80 | 102 | 164 | 1667 | 13 |
| surprise | 6 | 9 | 6 | 3 | 16 | 1 | 74 |

### D4 / VA-only

| 실제 \ 예측 | happiness | angry | disgust | fear | neutral | sadness | surprise |
|---|---:|---:|---:|---:|---:|---:|---:|
| happiness | 42 | 173 | 0 | 11 | 250 | 40 | 0 |
| angry | 67 | 317 | 0 | 30 | 522 | 109 | 0 |
| disgust | 26 | 74 | 0 | 13 | 169 | 33 | 0 |
| fear | 28 | 77 | 0 | 13 | 200 | 43 | 0 |
| neutral | 63 | 127 | 0 | 22 | 477 | 122 | 0 |
| sadness | 112 | 171 | 0 | 48 | 1283 | 704 | 0 |
| surprise | 13 | 42 | 0 | 4 | 49 | 7 | 0 |

### D4 / Embedding

| 실제 \ 예측 | happiness | angry | disgust | fear | neutral | sadness | surprise |
|---|---:|---:|---:|---:|---:|---:|---:|
| happiness | 395 | 38 | 12 | 11 | 47 | 8 | 5 |
| angry | 75 | 594 | 69 | 64 | 106 | 128 | 9 |
| disgust | 30 | 47 | 172 | 27 | 22 | 15 | 2 |
| fear | 19 | 41 | 22 | 210 | 16 | 48 | 5 |
| neutral | 84 | 85 | 33 | 36 | 492 | 72 | 9 |
| sadness | 155 | 223 | 123 | 147 | 210 | 1436 | 24 |
| surprise | 8 | 10 | 4 | 7 | 24 | 3 | 59 |

### D4 / VA+Embedding

| 실제 \ 예측 | happiness | angry | disgust | fear | neutral | sadness | surprise |
|---|---:|---:|---:|---:|---:|---:|---:|
| happiness | 392 | 44 | 10 | 11 | 47 | 12 | 0 |
| angry | 78 | 592 | 69 | 58 | 109 | 134 | 5 |
| disgust | 27 | 50 | 160 | 25 | 28 | 20 | 5 |
| fear | 17 | 42 | 21 | 207 | 19 | 51 | 4 |
| neutral | 80 | 84 | 32 | 33 | 500 | 75 | 7 |
| sadness | 158 | 222 | 112 | 142 | 202 | 1464 | 18 |
| surprise | 11 | 11 | 6 | 4 | 23 | 2 | 58 |


## 해석

- 전체 데이터 D0에서는 embedding이 VA-only보다 높은 감정 구분 성능을 보였다. VA 추가(D0 VA+Embedding)는 Macro F1이 조금 높지만 WA·UA·Weighted F1은 낮았다. 차이의 통계적 유의성은 평가하지 않았다.
- Embedding만 비교하면 새 균형 조합 중 D3(모든 4:1 포함)가 전체 공통 test Macro F1과 UA에서 가장 높았다. 기존 D0 Embedding과 비교하면 WA·Macro F1·Weighted F1은 낮고 UA는 높아 지표에 따른 상충이 있다.
- Embedding 실험에서 D4의 중립4 조합 추가 제외는 D2 대비 전체 test macro-F1을 높이지 못했다. 중립은 만장일치만 남아 학습 분포가 달라졌다.
- D1의 dev 선택 집단은 만장일치이며 D2–D4는 공통 inclusive 4명 이상 dev를 사용했다. 실험 간 변화의 원인을 데이터 필터 하나로 단정하지 않는다. seed=20261015 한 번의 결과다.
- 이 문서는 감정 분류 성능이다. 연속 VA 회귀 정확도·음성–emoji 적합도·실제 사용자 평가는 포함하지 않는다.

### 조합별 입력 비교 (전체 공통 test)

| 조합 | 최고 WA 입력 | 최고 UA 입력 | 최고 Macro F1 입력 | 최고 Weighted F1 입력 |
|---|---|---|---|---|
| D0 | Embedding | Embedding | VA+Embedding | Embedding |
| D1U | Embedding | Embedding | Embedding | Embedding |
| D1B | VA+Embedding | VA+Embedding | VA+Embedding | VA+Embedding |
| D2 | VA+Embedding | VA+Embedding | VA+Embedding | VA+Embedding |
| D3 | VA+Embedding | VA+Embedding | VA+Embedding | VA+Embedding |
| D4 | VA+Embedding | Embedding | VA+Embedding | VA+Embedding |

이 표는 관측된 수치의 요약이며 test 기반 모델 재선택 또는 통계적으로 확정된 우열을 의미하지 않는다. 추가 10개 모델의 프로토콜은 [학습 설정](<../fine tuning/results/remaining-feature-modes-2026-10-21/protocol.json>)에 있다.

## 원본 및 재현

예측·checkpoint 입력의 SHA-256과 ID/정답 검증 결과는 [verification.json](<../fine tuning/results/ser-comparison-2026-10-21/verification.json>)에 보존했다.

- [전체 지표 CSV](<../fine tuning/results/ser-comparison-2026-10-21/metrics.csv>): 모든 표와 연차별 WA·UA·Macro F1·Weighted F1.
- [전체 혼동행렬 CSV](<../fine tuning/results/ser-comparison-2026-10-21/confusion_matrices.csv>): 18모델 × 8평가 집단의 원시 개수·행 정규화 비율.
- [감정별 지표 CSV](<../fine tuning/results/ser-comparison-2026-10-21/per_class_metrics.csv>): support·예측 수·Precision·Recall·F1.
- [실험 수행 여부 CSV](<../fine tuning/results/ser-comparison-2026-10-21/experiment_coverage.csv>): 18개 조합 중 18개 평가, 0개 미학습.
이전 Micro F1·Recall·Precision 및 Soft CE·Brier 표는 현재 문서의 성능 지표 세트에서 제외했다. 원래 학습·예측 파일은 보존했다.

재현: 프로젝트 루트에서 `python "fine tuning/build_ser_comparison_report.py" --refresh` (NumPy·Matplotlib 필요). 기존 저장 예측에서 파생 문서·집계·그림만 갱신한다.

| 조합 / 입력 | 모델 | 저장 예측 |
|---|---|---|
| D0 / VA-only | [checkpoint](<../fine tuning/results/soft-label-va-2026-10-15/mlp16.pt>) | [predictions](<../fine tuning/results/soft-label-va-2026-10-15/test_predictions.csv>) |
| D0 / Embedding | [checkpoint](<../fine tuning/results/embedding-7emotion-2026-10-15/heads/embedding_mlp64.pt>) | [predictions](<../fine tuning/results/embedding-7emotion-2026-10-15/heads/embedding_test_predictions.csv>) |
| D0 / VA+Embedding | [checkpoint](<../fine tuning/results/embedding-7emotion-2026-10-15/heads/embedding_va_mlp64.pt>) | [predictions](<../fine tuning/results/embedding-7emotion-2026-10-15/heads/embedding_va_test_predictions.csv>) |
| D1U / VA-only | [checkpoint](<../fine tuning/results/remaining-feature-modes-2026-10-21/D1U_va_only/head.pt>) | [predictions](<../fine tuning/results/remaining-feature-modes-2026-10-21/D1U_va_only/test_predictions.csv>) |
| D1U / Embedding | [checkpoint](<../fine tuning/results/unanimous-balanced-2026-10-21/unanimous_unweighted.pt>) | [predictions](<../fine tuning/results/unanimous-balanced-2026-10-21/test_predictions.csv>) |
| D1U / VA+Embedding | [checkpoint](<../fine tuning/results/remaining-feature-modes-2026-10-21/D1U_embedding_va/head.pt>) | [predictions](<../fine tuning/results/remaining-feature-modes-2026-10-21/D1U_embedding_va/test_predictions.csv>) |
| D1B / VA-only | [checkpoint](<../fine tuning/results/remaining-feature-modes-2026-10-21/D1B_va_only/head.pt>) | [predictions](<../fine tuning/results/remaining-feature-modes-2026-10-21/D1B_va_only/test_predictions.csv>) |
| D1B / Embedding | [checkpoint](<../fine tuning/results/unanimous-balanced-2026-10-21/unanimous_balanced.pt>) | [predictions](<../fine tuning/results/unanimous-balanced-2026-10-21/test_predictions.csv>) |
| D1B / VA+Embedding | [checkpoint](<../fine tuning/results/remaining-feature-modes-2026-10-21/D1B_embedding_va/head.pt>) | [predictions](<../fine tuning/results/remaining-feature-modes-2026-10-21/D1B_embedding_va/test_predictions.csv>) |
| D2 / VA-only | [checkpoint](<../fine tuning/results/remaining-feature-modes-2026-10-21/D2_va_only/head.pt>) | [predictions](<../fine tuning/results/remaining-feature-modes-2026-10-21/D2_va_only/test_predictions.csv>) |
| D2 / Embedding | [checkpoint](<../fine tuning/results/four-vote-balanced-2026-10-21/exclude_mixed.pt>) | [predictions](<../fine tuning/results/four-vote-balanced-2026-10-21/test_predictions.csv>) |
| D2 / VA+Embedding | [checkpoint](<../fine tuning/results/remaining-feature-modes-2026-10-21/D2_embedding_va/head.pt>) | [predictions](<../fine tuning/results/remaining-feature-modes-2026-10-21/D2_embedding_va/test_predictions.csv>) |
| D3 / VA-only | [checkpoint](<../fine tuning/results/remaining-feature-modes-2026-10-21/D3_va_only/head.pt>) | [predictions](<../fine tuning/results/remaining-feature-modes-2026-10-21/D3_va_only/test_predictions.csv>) |
| D3 / Embedding | [checkpoint](<../fine tuning/results/four-vote-balanced-2026-10-21/include_mixed.pt>) | [predictions](<../fine tuning/results/four-vote-balanced-2026-10-21/test_predictions.csv>) |
| D3 / VA+Embedding | [checkpoint](<../fine tuning/results/remaining-feature-modes-2026-10-21/D3_embedding_va/head.pt>) | [predictions](<../fine tuning/results/remaining-feature-modes-2026-10-21/D3_embedding_va/test_predictions.csv>) |
| D4 / VA-only | [checkpoint](<../fine tuning/results/remaining-feature-modes-2026-10-21/D4_va_only/head.pt>) | [predictions](<../fine tuning/results/remaining-feature-modes-2026-10-21/D4_va_only/test_predictions.csv>) |
| D4 / Embedding | [checkpoint](<../fine tuning/results/neutral-minority-balanced-2026-10-21/neutral_minority_only.pt>) | [predictions](<../fine tuning/results/neutral-minority-balanced-2026-10-21/test_predictions.csv>) |
| D4 / VA+Embedding | [checkpoint](<../fine tuning/results/remaining-feature-modes-2026-10-21/D4_embedding_va/head.pt>) | [predictions](<../fine tuning/results/remaining-feature-modes-2026-10-21/D4_embedding_va/test_predictions.csv>) |
