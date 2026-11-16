# 1A: VA-only 7감정 soft-label 학습 결과

기존 frozen V/A 두 값으로만 학습했다. 목표는 평가자 5명의 감정 응답 분포다. encoder fine-tuning·emoji 학습·VA 회귀 정답 생성은 수행하지 않았다.

분할: {'test': 6585, 'train': 30805, 'dev': 6585}. seed=20261015. 화자 독립이 보장되지 않는 탐색적 내부 holdout이다.

## 개발 집단에서 선택

| model | best epoch | dev soft CE |
|---|---:|---:|
| train_prior | N/A | 1.676223 |
| linear | 226 | 1.634753 |
| mlp16 | 300 | 1.631844 |

선택 모델: **mlp16**. test를 보기 전에 selection_before_test.json으로 기록했다.

## Test: 선택 모델과 고정 prior

| model | soft CE ↓ | Brier ↓ | expected vote agreement ↑ | majority macro-F1 ↑ | majority UAR ↑ |
|---|---:|---:|---:|---:|---:|
| train_prior | 1.6770 | 0.4328 | 0.3864 | 0.0849 | 0.1429 |
| mlp16 | 1.6242 | 0.4070 | 0.3994 | 0.1291 | 0.1700 |

soft CE는 전체 음성의 응답 분포를 대상으로 계산한다. target entropy가 이 경험적 분포에 대한 최솟값이며, KL도 summary.json에 기록한다. Brier는 7개 클래스 제곱 오차의 합을 음성별로 평균한다.
Hard 지표는 3표 이상 엄격 다수결 음성에만 계산한다. 2–2–1과 2–1–1–1을 임의 hard 정답으로 바꾸지 않는다. macro-F1은 7개 클래스, UAR은 해당 집단에 정답이 존재하는 클래스 기준이다.

연차·최다 표 수·응답 조합별 결과는 `test_stratified_metrics.csv`, label별 결과는 `selected_majority_confusion.csv`에서 확인한다. 평가자 세기는 manifest에 보존하며 합의도로 치환하지 않는다.

## 후속 단계

이번 MLP의 hard argmax 예측은 Angry와 Sadness에만 몰렸다. 다른 5개 label의
recall은 0이다. 감정 빈도만 출력하는 prior보다 soft 분포 지표는 개선됐지만,
7감정을 충분히 구별하는 성능을 확보한 것은 아니다. 이번 고정 설정의 기준 결과로
보존하며 test를 근거로 hyperparameter나 분할을 재조정하지 않는다.

`verify_va_soft_labels.py`는 원본 응답·세기·SHA, 중복 음성 누수, train-only 표준화,
dev-only 모델 선택과 저장된 checkpoint의 예측 재현을 검사한다.

동일 split_manifest의 고정 음성 encoder embedding으로 1B를 수행한다. VA-only 결과를 본 뒤 test 구성이나 hyperparameter를 바꿔 재평가하지 않는다. embedding 캐시와 작은 head를 우선 비교하고, encoder 미세조정은 별도 실험으로 둔다.

## 재현과 파일

저장소 루트: `.venv/Scripts/python.exe "fine tuning/train_va_soft_labels.py" --output "fine tuning/results/<new-run>"`

- `protocol.json`, `split_manifest.jsonl`: 원본 해시, 전처리, 정답, 세기, 고정 분할
- `linear.pt`, `mlp16.pt`: 학습된 head, feature/label 순서, best epoch
- `learning_curves.csv`, `selection_before_test.json`: 학습 곡선과 dev 선택 근거
- `summary.json`, `test_predictions.csv`, `test_stratified_metrics.csv`, `*_majority_confusion.csv`: 결과

완료된 출력 디렉터리에서는 재실행을 거부해 우발적인 test 반복 평가를 막는다. 새 디렉터리로 같은 실험을 재현할 수 있으나 이를 새 독립 검증으로 세지 않는다.
