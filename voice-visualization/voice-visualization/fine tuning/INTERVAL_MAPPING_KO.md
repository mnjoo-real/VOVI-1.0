# SD 구간 기반 emoji 매핑

실행: 프로젝트 루트에서 `.venv/Scripts/python.exe "fine tuning/build_interval_mapping.py"`.
결과는 `results/interval-mapping-2026-10-21/`에 저장한다. 재실행에는 다른 `--output`을 지정한다.

## 정의

- 설문: 지정된 2026-10-14 CSV만 사용한다. 80 trial이 완전한 세션의 분석 포함·비연습 응답을 사용한다. 반복 응답은 participant_code×emoji 안에서 먼저 평균하고 사람 간 표본 SD(ddof=1)를 계산한다. 따라서 반복 trial을 독립 표본으로 세지 않는다. 모든 개별 반응의 산포와는 다른 추정량이다.
- 20개 emoji 각각 V/A 평균±1 SD 직사각형을 만든다. `--k`로 배수를 지정한다. 원시 통계는 보존하고 설문 좌표를 `(x+1)/2`, SD를 `SD/2`로 변환한다.
- 음성: 기존 고정 manifest의 성공 VA 중 5명 가운데 동일 감정 3명 이상 합의한 자료를 선택한다. Neutral과 복합 조합도 같은 기준이다. 2–2–1은 제외한다.
- 음성 VA는 audEERING의 nominal [0,1]을 그대로 사용한다. 설문과 모델을 각각 z-score하거나 관측 min-max로 늘려 의미 차이를 숨기지 않는다. 숫자 범위를 맞추는 것은 의미 보정이 아니다.
- 음성 구간: 세 연차의 train 표본을 모아 7감정별 평균±SD를 계산하고 각 음성에 다수결 감정의 구간을 연결한다. 연차별로 별도 정규화하지 않는다. 이 구간은 같은 감정의 음성 간 분포이며 개별 발화의 측정 오차·불확실성이 아니다.
- embedding은 각 차원별 train 평균·표본 SD로 z-score한다. 원시 embedding은 기존 SQLite에 보존된다. 정규화 벡터와 감정별 차원별 평균±SD를 저장한다. 1024차원 embedding을 2차원 설문과 직접 중첩시킬 수 없으므로 VA 매핑 점수에는 넣지 않는다.
- 매핑은 2D rectangle IoU(교집합 면적/합집합 면적)가 가장 큰 emoji다. 매칭 직사각형만 [0,1]로 자르고 원래 경계는 보존한다. 중첩 0 또는 최고점 동률이면 emoji를 보류한다. IoU는 확률이나 정확도가 아니다.

## 산출물

- `emoji_intervals.json`: 20개 원시·정규화 통계, covariance, Q16/Q84, 실제 SD 직사각형 포함률.
- `audio_class_intervals.json`: train 감정별 VA 구간 및 20개 emoji 전체 순위.
- `embedding_class_intervals.json`: train 감정별 정규화 embedding 구간.
- `normalized_features.npz`: 선택된 모든 음성의 정규화 embedding, VA, ID, split, label, train scaler. 행 순서는 배열 사이에 동일하다.
- `audio_mappings.jsonl`: 음성 ID별 주석 조건부 구간과 매핑. embedding 구간은 감정 키로 참조한다.
- `manifest.json`: 입력 해시, cache identity, 분모, 정규화 정의와 한계.

## 적절성 및 권장 대안

평균±SD는 기술통계 기준선으로 적합하지만 최종적인 개인별 예측 구간은 아니다. 정규분포에서 한 축의 ±1 SD 포함률은 약 68.27%이며, 두 축이 독립이면 직사각형 포함률은 약 46.6%다. 2차원 68% 영역으로 부르면 안 된다. 유계·비대칭·다봉 분포에서는 실제 포함률이 달라진다. 평균의 신뢰구간도 아니다.

먼저 현재 저장한 Q16–Q84와 실제 포함률을 비교하는 것을 권장한다. 분위수는 비대칭을 반영하지만 V/A 의존성은 반영하지 않는다. 다음 비교는 covariance를 반영한 2차원 Gaussian 타원 또는 표본 수가 충분한 경우 KDE의 확률밀도 중첩이다. Gaussian은 한 덩어리의 타원형 분포를 가정하고 KDE는 대역폭과 표본 수에 민감하므로 무조건 더 우수한 방법은 아니다. 사전에 정한 dev 평가로 선택해야 한다.

가장 우선적인 한계는 설문 VA와 음성 모델 VA의 교차 도메인 보정이다. 동일 음성에 대한 사람의 연속 VA 또는 음성–emoji 적합도 응답을 확보한 후 train/dev에서 보정하고 별도 holdout에서 검증하는 것이 우선이다. 현재 주석 조건부 매핑은 emoji 정답도, 그 정확도를 검증한 결과도 아니다.

새 음성의 경로는 별도 구현·검증이 필요하다. 기존 SER의 7감정 확률 p(c|audio)를 이용하면 감정별 평균 μc와 covariance Σc에서 μ=Σpcμc, Σ=Σpc[Σc+(μc−μ)(μc−μ)ᵀ]로 혼합 분포를 구성할 수 있다. 이것도 보정된 개별 발화 불확실성은 아니며 embedding을 직접 VA 단위로 바꾸는 과정도 아니다. 실제 연속 VA 정답이 확보되면 embedding+VA를 입력으로 평균·covariance 또는 분위수를 예측하는 분포 회귀와 calibration을 비교할 수 있다.

현재 스크립트는 추론·재학습을 수행하지 않고 기존 운영 provider 및 checkpoint를 변경하지 않는다.

## 실제 실행 결과

설문 완전 세션 40개, 참여자 40명, 분석 응답 2,400개로 20개 emoji 구간을 생성했다. 음성은 총 36,665개가 선택됐다. 7감정별 train 구간의 최고 IoU는 Angry/Disgust/Fear/Happiness/Surprise에서 `neutral`(😐), Neutral/Sadness에서 `expressionless`(😑)였다. 20개를 모두 후보로 사용했지만 결과는 두 emoji에 집중됐다. 단순한 범위 변환과 구간 중첩만으로는 의미 있는 20종 매핑이 확보되지 않았다. 설문 SD 직사각형의 실제 포함률은 emoji별 35–80%였다. 이 수치와 매핑은 성능 정확도가 아닌 기술통계·진단 결과다.

참고: [NIST: 정규분포 coverage factor](https://www.nist.gov/pml/nist-technical-note-1297/nist-tn-1297-6-expanded-uncertainty), [NIST: 평균 신뢰구간](https://itl.nist.gov/div898/handbook/prc/section1/prc14.htm), [다변량 분포 회귀 연구](https://www.jmlr.org/papers/v23/21-0585.html).
