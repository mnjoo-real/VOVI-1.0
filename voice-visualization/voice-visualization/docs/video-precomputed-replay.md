# GPU 사전 분석 영상 재생

`notebooks/video_precomputed_overlay_gpu.ipynb`는 분석과 표시를 분리한다.
기존 `video_live_overlay_gpu.ipynb`와 저장된 실행 출력은 유지한다.

## 입력과 실행

- 한국어: `MyDrive/0_VOVI/voice-visualization/data/video/Korean`, `VIDEO_GROUP="Korean"`.
- 영어: `MyDrive/0_VOVI/voice-visualization/data/video/English`, `VIDEO_GROUP="English"`.
- 폴더의 모든 MP4를 탐색하므로 파일명을 코드에 직접 입력할 필요가 없다.
- 처음은 Colab GPU에서 `MODE="preprocess"`로 1~6번 코드 셀을 실행한다.
- 이후 `MODE="display"`로 1~6번을 실행하면 설치·모델 다운로드·추론을 건너뛴다. CPU 런타임으로 재생 가능하다.
- 7번 종료 셀은 재생이 끝난 뒤에만 실행한다.

결과는 `MyDrive/0_VOVI/voice-visualization/results/video_replay/<VIDEO_GROUP>/`에 저장한다.
각 영상의 `clips/<ID>/`에 `video.mp4`, `audio.mp3`, `events.json`, `report.json`, `complete.json`이 있다.
입력 파일 SHA256, 전처리 코드·설정·학습된 head의 해시가 같은 완료 결과는 재사용한다.
실패한 영상에는 완료 표시를 새로 만들지 않으며, 다시 실행하면 완료된 영상을 건너뛰고 재시도한다.
완료 전 중단된 영상은 해당 영상의 분석을 처음부터 다시 한다. 발화 단위 재개는 지원하지 않는다.
manifest의 `COMPLETE`는 전체 완료, `PARTIAL`은 일부 영상 실패를 뜻한다.
노트북의 `--retry-failed`는 원본 해시가 같은 정상 완료 영상을 원래 파이프라인 출처와 함께 유지하고 실패·신규 영상만 처리한다.

## 분석과 표시의 구분

전처리는 기존 `benchmark_gpu_pipeline.py`의 STT → 한국어 CTC → 음향 스타일 → 학습된 7감정 SER를 사용한다.
분석은 MP4에서 추출한 16kHz 모노 PCM으로 수행하며 MP3는 별도로 저장한다.
기존 LiveSession의 라이브 적응 규칙을 사전 계산하는 것으로, canonical offline 정렬·검증 정책을 바꾸지 않는다.
GPU 보고서의 가상 도착/지연 지표를 실제 재생 화면의 지연으로 해석하지 않는다.

영상 전용 `benchmark_video_pipeline.py`는 STT 구간이 겹치거나 PCM 길이를 초과하면
실제 오디오 범위와 앞 구간 종료 시각의 교집합으로 제한한다. 남는 구간이 없으면 제외하고 원문·원래 시각·사유를 기록한다.
원래 단어 시각은 보존하므로 경계가 맞지 않는 단어는 기존 `segment_fallback`으로 표시한다.
균등 분배한 가짜 음절 시각을 만들지 않으며, 경계 변경·누락은 `VIDEO_TIMESTAMP_RECOVERY` 경고에 남긴다.
이는 영상 재생용 복구 정책이며 연구용 `backend/preprocess.py`와 canonical offline 검증에는 적용되지 않는다.

표시는 `video.currentTime`만 사용한다. 일시정지·탐색·배속 변경 시 같은 시각에는 같은 표시 상태가 나온다.
서버는 정적 파일 GET/Range 요청만 처리하며 GPU 모델이나 live POST 인증을 사용하지 않는다.
따라서 이전 Colab 프록시의 `Use the local live-caption page` 오류 경로를 거치지 않는다.
단어 시작 시 paint-on으로 표시하고, 유효하게 정렬된 음절에 기존 색·굵기·스타일 기호를 적용한다.
영어는 기존 단어 단위 대체 표시를 사용한다. 음절 시간을 임의로 생성하지 않는다.

## Emoji 위치와 이력

[emotion-emoji.md](emotion-emoji.md), [final-emoji-pipeline.md](final-emoji-pipeline.md),
[ahn-live.md](ahn-live.md)와 원 논문을 참고했다.

- 이모지 영역은 자막 영역 위에 별도 행으로 두고 화면 가로 중앙에 정렬한다.
- 기존 Twemoji SVG를 그대로 사용하고 자막 텍스트 안에는 삽입하지 않는다.
- 초기 중립은 UI 기본값이다. 확정된 accepted 예측만 이모지를 바꾼다.
- uncertain/누락/실패는 이전 상태를 유지한다. 기본/유지 상태를 새 중립 예측으로 기록하지 않는다.
- 각 발화의 첫 단어 시각부터 저장된 발화 감정을 적용한다. 이는 사전 계산한 시각적 재생이며 인과적인 실시간 감정 검출이 아니다.
- 되감기·다시 시작 때 현재 영상 시각까지의 이력을 다시 계산하므로 미래 감정이 남지 않는다.
- Only STT / Ahn 모드에서는 이모지를 숨긴다.

영화 배경음악·겹치는 화자·감정 정답 품질은 검증되지 않았다. 기존 임시 매핑과 confidence/margin 값은 유지한다.
한국어 영상의 실제 GPU 분석·Colab 재생은 사용자 런타임에서 확인해야 한다.

## 로컬 재생

### VA 표시

`EmbeddingSER`는 7감정 분류 외에 기존 audEERING 회귀 head의 `emotion.raw_va`도 저장한다.
`upgrade_video_va.py`는 이 실제 회귀값을 발화별 `va.json`으로 내보낸다. STT/SER 재실행과 추가 GPU 추론은 없다.
기존 완료 영상도 display 셀에서 자동 갱신하며, 현재 실행 중인 세션에는 `notebooks/add_video_va.py`를 적용할 수 있다.

오른쪽 위에 Valence/Arousal 숫자와 막대를 표시한다. 발화 첫 단어부터 마지막 단어 종료까지 같은 발화의 값을 표시한다.
발화 사이·누락·분석 불가 구간은 `—`로 표시하며 이전 값을 유지하거나 중립값으로 채우지 않는다.
분류가 uncertain이어도 유효한 회귀 출력은 그대로 표시한다. VA와 분류 confidence는 서로 다른 출력이다.
숫자·저장값은 원시 회귀값을 유지하고, 막대 길이만 화면 범위 0~1에 제한한다.
이는 전체 발화로 미리 추출한 값의 재생 시뮬레이션이다. 프레임별·슬라이딩 윈도우 분석이나 인과적 실시간 검출이 아니다.
survey 상대 VA로 변환하지 않으며 이모지 선택 정책에도 사용하지 않는다.
모델 버전상 raw VA가 저장되지 않은 과거 발화는 `unavailable`로 남는다. 없는 값을 만들어내지 않는다.

### 정적 서버 실행

저장된 결과 폴더를 내려받은 뒤 저장소에서 다음 명령을 실행해도 된다. 모델·GPU는 필요 없다.

```powershell
python scripts/serve_video_replay.py --directory "C:/path/to/saved/Korean" --port 8001
```

브라우저에서 `http://127.0.0.1:8001/index.html`을 연다.
HTML 파일을 `file://`로 직접 열면 JSON fetch가 차단될 수 있으므로 정적 서버를 사용한다.
