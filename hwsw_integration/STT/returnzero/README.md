# ReturnZero (RTZR) streaming STT

노트북 마이크 → RTZR 스트리밍 STT(WebSocket) → OLED2 자막. 다른 로컬 엔진(`SenseVoiceSmall` 등)과 같은 구조라 단독 실행과 `0_RUN` 연결이 모두 됩니다.

## 준비

1. `.env.example`을 같은 폴더의 `.env`로 복사하고(이미 복사해 둠) 값을 채운다.
   ```
   RTZR_CLIENT_ID=...
   RTZR_CLIENT_SECRET=...
   ```
   `.env`는 `.gitignore`에 들어 있다. 실제 환경변수가 있으면 그 값이 우선한다.
2. 의존성: `websockets` (`.venv\Scripts\python.exe -m pip install websockets`).

## 실행

```powershell
# 단독 (ESP32 없이 자막만 확인)
.\STT\returnzero\run.cmd --no-device
# 0_RUN에서 (감정은 --local-ser 로컬 모델, 방향은 ESP32)
.\0_RUN\run_stt_ser.cmd --engine returnzero --noise-profile <noise_profile.json>
```

## 동작

- 발화가 시작될 때(RMS ≥ `--vad-rms`, 기본 0.012) WebSocket 세션을 열고, 직전 0.2초부터 16kHz LINEAR16으로 보낸다. `--silence-sec`(0.6초) 동안 조용하면 `EOS`를 보내고 최종 결과를 받은 뒤 닫는다. 침묵 구간은 전송·과금되지 않는다.
- 말하는 동안 중간 결과(partial)로 자막을 갱신하고, 서버가 한 발화를 여러 final로 나누면 이어 붙여 최종 자막 하나로 표시한다.
- 토큰은 `POST /v1/authenticate`로 받고 만료 5분 전에 다시 받는다. 시작할 때 한 번 인증해 잘못된 키를 바로 알린다.
- 옵션: `--rtzr-itn true|false`(숫자·단위 표기), `--rtzr-disfluency-filter true|false`(간투어 제거), `--max-sec 15`.
- 인터넷이 필요하다. 대회장에서는 Dosirak이 이 트래픽(발화 중 약 32KB/s)도 함께 실어 나른다.
- **Ahn speech style**(기본 켜짐, `0_RUN --style plain`이면 끔): 최종 자막에 `~` `!` `…`를 붙인다. RTZR final의 단어 시각(`words[].start_at`은 그 final의 `start_at` 기준 ms, `duration` ms)을 세션 기준 초로 바꾸고, 세션 동안 보낸 오디오로 Ahn 규칙(피치·RMS·길이·간격)을 계산한다. 단어 단위 시각이라 음절 정렬 없이 `word_fallback`으로 처리된다. 실행마다 처음 약 20단어는 준비 구간(로그 `style warm-up n/20 words`)이라 표시가 없다.

## 테스트

```powershell
.\.venv\Scripts\python.exe -m unittest STT\returnzero\test_rtzr.py
```
가짜 스트리밍 서버로 세션 열기·partial·final 이어 붙이기·EOS를 확인한다. 실제 키나 네트워크는 쓰지 않는다.
