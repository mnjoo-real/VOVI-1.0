# speech_full 원시 VA 시간 그래프

`data/audio/speech_full.wav` 전체 약 1,027.09초를 디코딩해 frozen audEERING 모델로 실제 추론했다. 파일은 확장자와 달리 MP3/44.1kHz/stereo다. 원본은 변경하지 않고 mono 평균 후 16kHz로 리샘플링했다. 모델 revision과 파일 해시는 `manifest.json`에 있다.

- 최근 3초 창을 1초 간격으로 분석하며 EOF에 마지막 창 하나를 추가했다.
- 전체 1,026개 창 중 VA 추출 성공 1,013개, 완전 무음 13개, 오류 0개.
- 완전 무음은 감정 중립으로 대체하지 않고 VA를 비워두었다. 그 밖의 창은 낮은 음량·배경 소리 가능성까지 포함한 원시 출력이다. 별도 VAD나 화자 분리는 수행하지 않았다.
- 그래프의 시각은 분석 창의 **끝**이다. 예를 들어 10초의 점은 7~10초 음성으로 추론한 값이다. 추론 결과 도착 시각이나 실제 감정 전환 정답 시각은 아니다.
- 서로 겹치는 창을 독립적인 평가 표본으로 세면 안 된다.
- V 범위는 약 0.179~1.019, A는 0.240~0.998이다. 원시 회귀 출력은 자르거나 설문 좌표로 변환하지 않았다.

## 보기

1. [전체 PNG](raw_va_time.png): 위부터 V, A, RMS다.
2. [음성 탐색용 HTML](raw_va_time.html): 브라우저로 열고 그래프를 클릭하면 원본 음성의 해당 시각으로 이동한다. 오디오를 포함한 파일이 아니라 `../../../data/audio/speech_full.wav`를 참조하므로 현재 폴더 구조를 유지한다.
3. [창별 CSV](raw_va_windows.csv)와 `raw_va_windows.jsonl`: 실제 구간, 원시 V/A/D, RMS, 추론 시간, 상태를 보존한다.

`summary.json`은 전체 추출 완료(`complete: true`)를 기록한다. JSONL·CSV·SQLite 값 일치, 시간 순서·중복 없음, EOF 포함, 유한한 VA 값, SQLite 무결성과 HTML JavaScript 문법을 확인했다(`validation.json`). 모델의 감정 정확도나 인간 청취 검증이 완료됐다는 뜻은 아니다.

재실행은 저장소 루트에서 `.\.venv\Scripts\python.exe "fine tuning/plot_temporal_va.py"`다. 입력/설정이 같으면 체크포인트를 재사용한다. PNG만 다시 만들려면 matplotlib가 설치된 Python에서 `python "fine tuning/plot_temporal_va.py" --plot-only`를 실행한다. `preview-30s/`는 초기 30초 동작 확인 자료이며 전체 결과와 구분한다.

다음 분석에서는 큰 변화 구간과 변화가 적은 구간을 함께 청취하고 화자·배경 소리·구간 길이의 영향을 확인한다. 현재 그래프를 바로 여섯 emoji에 매핑하지 않는다.
