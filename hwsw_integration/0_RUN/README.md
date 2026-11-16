# 0_RUN — STT + SER 통합 실행

노트북 마이크 한 개로 **자막(OLED2)** 과 **감정 이모지(OLED1)** 를 같이 표시한다. 기본 모드(`remote-d0`)는 한 발화를 Colab GPU에 한 번만 보내고, 서버가 같은 발화의 전사문(Whisper)과 감정(D0_embedding)을 함께 돌려준다.

```text
노트북 마이크 → 발화 끝 감지 → HTTPS+토큰 → Colab GPU: Whisper(전사) + D0_embedding(감정)
                              ← 전사문 + 7감정 확률 ←
→ OLED2: 자막      OLED1: 이모지(기본 😐, 감정 감지 시 변경 후 복귀)
```

| 파일 | 역할 |
| --- | --- |
| `colab_d0_server.ipynb` | Colab에서 실행. D0_embedding과 Whisper를 GPU에 올리고 터널을 열어 URL·토큰을 출력 |
| `stt_ser_oled.py` | 노트북에서 실행. 마이크 → Colab → 두 OLED(또는 PNG) |
| `run_stt_ser.cmd` | 위 스크립트를 기존 `.venv`로 실행하는 래퍼 |
| `speech_style.py` | Colab이 준 단어 시각 + 로컬 발화 오디오로 `Ahn/` 규칙을 돌려 자막에 `~` `!` `…`를 붙임 |

## 준비

1. Drive 최상위에 `SER/D0_embedding` 폴더(631MB)를 `D0_embedding`이라는 이름으로 올린다.
2. Colab에서 `colab_d0_server.ipynb`를 열고 런타임을 GPU로 바꾼 뒤 셀을 위에서부터 실행한다. 마지막 출력 셀이 노트북용 명령(URL·토큰 포함)을 보여 준다. URL과 토큰은 세션마다 바뀐다.

## 실행

`hwsw_integration` 폴더의 PowerShell에서:

```powershell
$env:D0_TOKEN="<Colab이 출력한 토큰>"
.\0_RUN\run_stt_ser.cmd --no-device --ser-url https://xxxx.trycloudflare.com
```

- 실행 중 화면이 바뀔 때마다 `0_RUN\output\oled1_latest.png`(이모지, OLED1)와 `0_RUN\output\oled2_latest.png`(자막, OLED2)를 다시 쓴다. ESP32 연결 여부와 무관하다. 끄려면 `--ser-png ''` / `--png ''`.
- `--no-device`: ESP32 없이 이 PNG만 만든다.
- `--no-device`를 빼면 ESP32 접속(포트 8765)을 기다렸다가 OLED2에 자막, OLED1에 이모지를 보낸다. 같은 포트를 쓰는 다른 서버는 먼저 끈다.
- `--engine sensevoice` / `--engine zipformer`: 로컬 STT로 말하는 중간 결과를 보여 주고 감정만 Colab에서 받는다.
- **Colab 없이(`--ser-url` 생략):** 자동으로 CPU 모드가 된다. STT는 로컬 SenseVoice(sherpa-onnx int8, `--engine sensevoice`), SER은 같은 모델이 내는 감정 태그(`ser_oled1.SherpaSenseVoiceSER`)를 쓴다. 추가 설치는 필요 없다. 이 모델은 무표정으로 쏠리는데 sherpa-onnx에서는 `--neutral-penalty` 보정을 할 수 없어 감정 변화가 Colab보다 드물 수 있다(보정이 필요하면 torch·funasr 설치 후 `SenseVoiceSER`). Ahn speech style은 Colab 모드에서만 적용된다.
- 자막 글자 크기는 길이와 상관없이 고정이다(`--font-size 16`, 기본). 16px은 한 줄에 한글 약 7자, 최대 3줄이며 더 길면 가장 최근 줄만 같은 크기로 보여 준다. 14는 더 많이, 18은 더 크게(2줄) 들어간다. `0`이면 `STT/oled_common.py`의 자동 크기(글자 수에 따라 변함)를 쓴다.
- 자주 쓰는 옵션: `--emoji-hold-sec 5`(감정 이모지 유지 시간), `--hold-sec 3`(자막 유지), `--ser-vad-rms 0.012`(발화 감지 민감도), `--mic-device ID`, `--list-mics`.

## 방향 화살표 (OLED1)

OLED1의 이모지 양옆에 말하는 방향을 화살표로 보여 준다. **LEFT / RIGHT일 때만** 해당 쪽에 화살표가 나오고, CENTER·판정 불가(조용함, 시작 직후)에는 아무것도 그리지 않는다. 글자(LEFT 등)는 표시하지 않는다.

- ESP32 마이크의 에너지 차이를 `CPU/pc`의 `DirectionEstimator`로 판정한다(안경 착용자 기준 MIC1·2 = RIGHT, MIC3·4 = LEFT). 그래서 **ESP32가 연결된 실행(`--no-device` 없이)에서만** 화살표가 나온다. 2026-10 이후 펌웨어가 필요하다.
- ESP32는 기본으로 원음 대신 마이크별 에너지만 보낸다(`--direction-stream energy`, 150Hz 고역통과는 ESP32에서). Wi-Fi 사용량이 약 37분의 1이라 Dosirak처럼 붐비는 2.4GHz에서도 끊기지 않는다. Wi-Fi가 잠깐 멈춰 오디오가 빠져도 세션은 유지된다.
- **기본값은 2026-10 보정 결과다** (`MIC/data/10sec_energy`, 0.5m, 말소리를 마이크 높이에서 재생, 검증 정확도 0.85): `--direction-mics 1_3`(MIC3 대 MIC1), `--direction-offset-db -0.67`(정면 소리의 D), `--direction-db 1.1`(그 주변 ±1.1dB). 4개 전체를 쓰려면 `--direction-mics all --direction-offset-db -0.19 --direction-db 0.95`. 착용 상태·말하는 높이가 달라지면 MIC 측정으로 다시 정한다.
- **장소마다 noise profile을 먼저 만든다.** 아무도 말하지 않을 때 `MIC\run.cmd record --label NOISE --stream energy --no-oled --seconds 10 --output 폴더` → `MIC\run.cmd noise_profile --data 폴더` → 이 실행에 `--noise-profile 폴더\noise_profile.json`. 소음 에너지를 빼고 무음 기준(floor)을 그 장소에 맞춘다. 없으면 floor 0.002를 쓴다.
- 그 밖의 옵션: `--direction-floor`, `--mic-gain`, `--noise-power`(프로필 대신 직접 지정).
- ESP32 없이 모양만 보려면 `--force-direction LEFT`(또는 `RIGHT`, `CENTER`).
- 이모지는 52px로 줄여 좌우 여백에 화살표가 들어간다. 판정이 바뀌는 데 약 0.5초가 걸린다(0.5초 평균 + 0.2초 간격 제한).

## Speech style (`--style ahn`, 기본)

`remote-d0`에서는 자막에 [Ahn](../Ahn/README.md) 스타일이 적용된다. Colab이 전사문과 단어별 시작·끝 시각을 돌려주고, 로컬에서 발화 오디오의 피치·RMS·길이·단어 간격을 측정해 `~`(늘임), `!`(강조), `…`(쉼)을 붙인다. 감정(SER) 결과는 스타일에 쓰이지 않는다. 끄려면 `--style plain`.

- 20단어 정도 말해야 warm-up이 끝나 마커가 나타난다(로그에 `style warm-up n/20 words`). 세션이 끝나면 통계도 사라진다.
- 단어 시각은 Whisper 값(단어 단위)이라 음절 정렬이 아니다. 색·굵기는 계산만 되고 1비트 OLED에는 마커 문자만 표시된다(`--verbose`로 로그 확인).
- 긴 침묵 뒤 첫 단어 앞에 `…`가 붙을 수 있다(발화 사이 간격도 쉼 판정에 포함).
- 서버가 단어 시각을 주지 않으면 그 발화는 일반 자막으로 표시된다. 로컬 엔진(`sensevoice`/`zipformer`)은 스타일을 적용하지 않는다.

## 이 폴더 밖에서 가져다 쓰는 코드

실행에는 아래 파일들이 필요하므로 옮기거나 지우면 안 된다.

- `STT/oled_common.py`(+ 로컬 엔진을 쓸 때 `STT/SenseVoiceSmall`, `STT/zipformer`): ESP32 연결, 자막 렌더링, CLI
- `CPU/pc/`: 프로토콜, 마이크 캡처, 한글 폰트 렌더링, 방향 추정(`DirectionEstimator`)
- `Ahn/`: speech style 규칙 엔진(수정하지 않고 가져다 씀)
- `SER/SenseVoiceSmall/ser_oled1.py`: 이모지 프레임(윤곽선), Colab 클라이언트(`RemoteD0`), 이모지 화면 로직, 발화 감지
- 의존성은 기존 `.venv`에 있다. `SER/D0_embedding`은 Colab용 모델 번들이라 로컬 실행에는 쓰지 않는다.
