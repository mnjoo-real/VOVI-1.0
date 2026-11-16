# 1B: frozen embedding 7감정 비교

기존 1A와 같은 음성·분할·5표 정답을 사용했다. encoder는 고정하고 head만 학습했다.
embedding은 전체 발화의 마지막 hidden state를 시간 평균한 1,024차원이다. embedding+VA는 1,026차원이다.

## Test 결과

| 모델 | soft CE ↓ | Brier ↓ | majority macro-F1 ↑ | majority UAR ↑ |
|---|---:|---:|---:|---:|
| prior | 1.6770 | 0.4328 | 0.0849 | 0.1429 |
| VA-only | 1.6242 | 0.4070 | 0.1291 | 0.1700 |
| embedding | 1.1998 | 0.2318 | 0.6414 | 0.6109 |
| embedding_va | 1.2052 | 0.2333 | 0.6439 | 0.6075 |

soft 지표는 전체 test, hard 지표는 3표 이상 엄격 다수결 집단이다. 표준화는 train만 사용하고 feature mode별 head를 dev CE로 선택한 후 test를 평가했다. 각 mode에서 탈락한 head는 test에서 비교하지 않았다.

연차·합의도·조합별 결과는 test_stratified_metrics.csv, label별 결과는 *_majority_confusion.csv에 있다. checkpoint와 예측·정답·분할 SHA를 보존했다.

화자/세션 ID가 없고 전체 자료와 VA 기준 test를 이미 탐색했으므로 외부 검증 또는 화자 독립 정확도로 해석하지 않는다. embedding 향상은 음성 내용·화자 특성도 반영할 수 있다. emoji 적합도와 VA 회귀 정확도는 평가하지 않았다.
