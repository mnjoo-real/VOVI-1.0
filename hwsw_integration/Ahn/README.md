# Ahn speech style (실시간 경로)

음향 측정값(피치·RMS·길이·단어 간격)만으로 자막 스타일을 정하는 규칙 기반 모듈입니다.
감정(SER) 결과는 이 모듈에 들어오지 않으며, 스타일은 감정 레이블로 바뀌지 않습니다.
기준은 `voice-visualization`의 `backend/live.py`(`OnlineStyles`), `backend/ahn_mapping.py`,
`frontend/live-core.js`(`liveSpans`)입니다. 오프라인 설정과 혼용하지 않습니다.

| 파일 | 역할 |
| --- | --- |
| `config/live.yaml`, `config.py` | silence_rms 0.008, 이력 2000, warmup 20, 분위수 0.95/0.90/0.90 |
| `config/ahn.yaml` | 색 `#83BF9A`/`#FFFFFF`/`#D35634`, 굵기 300/500/700/900, `~` `!` `…` |
| `mapping.py` | `pitch_to_color`(연속 RGB 보간), `volume_to_font_weight`(동일 폭 4구간) |
| `measure.py` | RMS, numpy 자기상관 F0(`estimate_pitch`), `aggregate_pitch` |
| `styles.py` | `OnlineStyles`(이력·기준·판정), `AhnStyler`(세션 시간축 gap + 피치 트랙) |
| `spans.py` | `live_spans`(단어 순차 표시·마커 순서), `to_style_tokens`(OLED 근사) |

## 사용

```python
from Ahn import AhnStyler, live_spans
styler = AhnStyler()                     # 세션당 하나; 확정 발화마다 호출
stats = styler.process_utterance(words, samples16k, origin=utterance_start_sec)
spans = live_spans(words, "ahn", elapsed=t)   # t = 첫 단어 시작 이후 경과 초; None이면 전체
```

`words`는 발화 로컬 시간의 dict(`text, start, end, units[{text, unit_type, start, end, alignment.status}]`)입니다.
정렬 조건(한글 음절 존재·모두 aligned·단어 구간 내부·겹침 없음)이 하나라도 깨지면 단어 전체를
`word_fallback`으로 처리하고 음절 시간을 임의로 나누지 않습니다. 현재 발화를 이력에 먼저 넣은 뒤 계산하며,
이미 표시한 자막은 소급 변경하지 않습니다. 늘임·강조·쉼은 모두 엄격한 `>`이고 warmup(duration 20개 미만) 중에는 꺼집니다.

## 한계

- 이 폴더는 규칙 엔진입니다. STT·음절 정렬(CTC)은 포함하지 않으며 `words` 형식으로 공급해야 합니다.
- F0 추정기는 YIN이 아닌 자기상관 대체 구현입니다. 주기성 0.6 컷오프는 임시값이며 기준 구현과 수치가 다를 수 있습니다.
- 분위수·warmup·이력 길이·silence_rms는 실시간 구현 기본값이며 논문 확정 상수나 사용자 검증값이 아닙니다.
- 화자를 분리하지 않아 세션의 주 화자가 한 명이라는 가정입니다.
- `to_style_tokens`는 색을 표현하지 못하는 1비트 OLED용 근사(굵기 700 이상 → 굵게, `~` `!` `…`)입니다.
  CPU 파이프라인(`CPU/pc/backends.py`)에는 아직 연결하지 않았습니다.

## 테스트

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s Ahn\tests -t . -v
```
