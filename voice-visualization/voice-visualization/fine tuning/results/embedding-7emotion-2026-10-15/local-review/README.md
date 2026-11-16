# Embedding 결과 로컬 점검 — 2026-10-15

다운로드한 원본 결과를 보존한 채 SQLite·manifest·checkpoint·예측·지표와 노트북 출력을 검사했다. 재학습이나 test 기반 재선정은 수행하지 않았다.

## Truncated 표시와 무결성

- 노트북 code cell 6개 모두 실행 완료, error output 0개. 마지막 summary JSON 전체가 보존되어 다운로드한 heads/summary.json과 일치한다.
- 저장된 노트북 출력에는 truncated 문구가 없다. UI의 긴 로그 생략 경고와 계산/파일 잘림을 구분한다. 파일별 중간 로그는 노트북에 모두 보존되지 않았지만 최종 산출물 누락은 발견하지 않았다.
- SQLite integrity_check=ok, 43,975개 벡터 모두 1,024차원·유한값, 오류 0개. 고정 분할은 1A와 바이트 단위로 동일하며 음성 SHA 중복 0개다.
- 양쪽 모델의 6,585개 예측을 다운로드 checkpoint로 재현했다. 기존 정답·train-only 표준화·dev 선택·soft/hard 지표와 혼동행렬을 재검산했다.
- T4 전체 추출 셀 약 2시간 14분(8,048초), head 학습/평가 약 6.95초. ZIP 준비·모델 초기 다운로드 시간은 별도다.

`cache/progress.json`은 25개마다 갱신된 중간 스냅샷이라 43,950개와 extracting으로 남아 있다. 최종 상태는 extraction_summary.json의 43,975개·complete=true와 실제 DB 행 수로 확인했다. 중단이나 누락을 뜻하지 않는다.

## 감정별 결과: embedding-only, 엄격 다수결

| label | n | precision | recall | F1 |
|---|---:|---:|---:|---:|
| happiness | 516 | 0.721 | 0.661 | 0.690 |
| angry | 1045 | 0.660 | 0.575 | 0.615 |
| disgust | 315 | 0.671 | 0.467 | 0.551 |
| fear | 361 | 0.694 | 0.540 | 0.607 |
| neutral | 811 | 0.617 | 0.593 | 0.605 |
| sadness | 2318 | 0.738 | 0.867 | 0.797 |
| surprise | 115 | 0.688 | 0.574 | 0.626 |

## 해석

- VA-only 대비 embedding-only의 macro-F1은 0.129→0.641, UAR은 0.170→0.611, soft CE는 1.624→1.200으로 개선됐다. 이전과 달리 7개 감정을 모두 예측한다.
- VA 추가 시 dev CE는 1.19557→1.19451로 근소하게 좋아졌지만 test CE는 1.19979→1.20517로 나빠졌다. test macro-F1은 0.64142→0.64392로 근소하게 높고 UAR은 낮아, VA 추가의 일관된 이점은 확인되지 않는다. test 결과로 feature mode를 재선정하지 않는다.
- 양쪽 MLP의 best epoch가 사전 상한 150이다. dev loss가 마지막까지 개선된 상태라 수렴 완료라고 단정하지 않는다. 추가 실험을 한다면 test를 보며 반복하지 말고 규약·평가 절차를 별도로 고정한다.
- Embedding-only에서 Angry 1,045개 중 285개, Neutral 811개 중 181개가 Sadness로 예측됐다. Disgust recall은 46.7%, Sadness recall은 86.7%다. 슬픔 편향이 줄었지만 남아 있다.
- Embedding-only의 3/5·4/5·5/5 집단 다수결 accuracy는 각각 53.2%·69.4%·85.8%다. 합의도가 높은 집단에서 더 잘 맞지만, 집단의 감정/연차 구성도 달라지는 기술통계이며 합의도를 감정 세기로 해석하지 않는다.
- 연차별 embedding-only macro-F1은 4차년도 0.443, 5차년도 0.447, 5차년도_2차 0.637이다. pooled 0.641만으로 연차별 성능이 같다고 해석하지 않는다. 연차별 희소 label 수와 confusion도 함께 봐야 한다.
- 감정별·연차별 표본 불균형이 크고 화자 ID가 없다. pooled 개선을 화자 독립 정확도·실제 회의 성능·emoji 적합도·VA 회귀 정확도로 해석하지 않는다.

재현: 저장소 루트에서 `.venv/Scripts/python.exe "fine tuning/review_embedding_results.py"`.
`validation.json`은 검증 결과와 입력 파일 SHA, `per_label_metrics.csv`는 두 모델의 감정별 precision/recall/F1을 보존한다.
