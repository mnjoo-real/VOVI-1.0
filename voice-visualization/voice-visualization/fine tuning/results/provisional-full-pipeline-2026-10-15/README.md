# 학습한 SER 통합 실행

실제 사용자 평가는 사용자 요청으로 보류하고 future work로 둔다. 본 결과는 모델 실행·연결 검증이며 사람의 적합도 평가나 인식 정확도 검증이 아니다.

실제 korean_sample.wav 전체 15.872초에서 STT → 음절 CTC 정렬 → Ahn 음향/시각 매핑 → 학습한 SER head → 임시 emoji까지 실행했다.
상태 PASS, 장치 {'stt': 'cpu', 'alignment': 'cpu', 'ser': 'cpu', 'ser_head': 'cpu'}, 최종 자막 2개, 단어 33개.
감정 상태: {'uncertain': 2}. 실제 선택 emoji: {}.
계산 RTF 17.579. 녹음의 가상 도착이며 물리적 마이크/브라우저/네트워크 지연은 검증하지 않았다.

## 실행 모델과 근거

고정 audEERING encoder와 실제 학습된 embedding_mlp64 checkpoint·train-only scaler를 사용한다. encoder fine-tuning은 하지 않았다. 7감정 응답 분포로 학습한 head이며, emoji 정답으로 학습한 모델이 아니다.
임시 정책: Happiness→😄, Sadness→😢, Angry→😡, Neutral→😐, Fear→😰, Surprise→😮. Disgust는 확정 자산 안에 대응 표현이 없어 보류한다. 😌·😍는 현재 label만으로 세분할 근거가 없어 사용하지 않는다.
의미적 대응에 기반한 engineering mapping이며 기존 내부 holdout 지표는 SER의 근거로만 사용한다. 음성–emoji 의미 적합도·DHH 사용성은 future work다. 설문 VA는 분류 임계값으로 쓰지 않는다.
7개 확률을 유지한 채 기존 confidence 0.65 / margin 0.15를 적용했다. unsupported label을 삭제·재정규화하거나 confidence를 세기로 바꾸지 않았다. 보류 시 UI는 이전/default 표시를 유지할 수 있으나 새 중립 예측을 뜻하지 않는다.

## 전체 녹음과 GPU 실행

17분 녹음의 로컬 replay enrichment 상태: {'complete': False, 'stage': 'not_completed_locally', 'source': 'speech_full.wav', 'cached_segments': 12}.
로컬 재생용 진단본: {'scope': 'diagnostic_prefix_only', 'seconds': 62.72, 'segments': 12, 'asr_alignment_reused': True, 'statuses': {'uncertain': 7, 'accepted': 4, 'unavailable': 1}, 'emojis': {'grinning_smiling_eyes': 1, 'angry': 3}}. 기존 자막·정렬·시각화를 재사용한 부분 구간이며 전체 녹음 완료나 STT 재실행 결과로 부르지 않는다.
전체 1027.09초 원본 녹음과 학습 head를 포함한 notebooks/full_audio_embedding_ser_gpu.ipynb를 만들었다. T4/G4에서 모두 실행하면 STT부터 전체를 다시 실행하고 Drive의 0_VOVI/fine tuning/provisional-full-pipeline-2026-10-15/full-audio/에 상세 report를 저장한다. 이 notebook의 GPU 전체 실행 결과는 아직 없다.
짧은 45.06초 버전은 notebooks/full_pipeline_embedding_ser_gpu.ipynb다. 기존 실행 notebook은 보존했다.

## 파일

- full_pipeline_cpu.json: 실제 녹음 기반 단계별 결과·모든 event·soft scores·provenance
- execution_summary.json: 실행 상태·표시 수·구간·장치·한계
- scripts/enrich_emotions.py: canonical 자막/정렬을 보존하며 전체 구간에 SER 결과를 붙이는 재개 가능한 경로
