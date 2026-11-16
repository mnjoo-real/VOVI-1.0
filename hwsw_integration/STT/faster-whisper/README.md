# STT → OLED2 테스트

노트북 마이크 → faster-whisper(CPU) → ESP32-S3의 **OLED2**에 실시간 자막을 표시하는 최소 테스트입니다. 펌웨어 재업로드는 필요 없습니다. 기존 `CPU/pc/`의 프로토콜·렌더러·마이크 수집·Whisper 끝점 검출을 그대로 가져다 쓰고, 방향 추정·감정·OLED1은 사용하지 않습니다.

```text
노트북 마이크 → faster-whisper → 한글 렌더링(128x64, 1bit) → TCP → ESP32 → OLED2
ESP32 마이크 4채널 오디오는 수신 후 버립니다. 버퍼가 차서 연결이 끊기는 것을 막기 위해서입니다.
```

## 단계별 테스트

`hwsw_integration` 폴더의 PowerShell에서 실행합니다. 서버가 쓰는 포트 8765를 기존 서버(`CPU`)가 사용 중이면 먼저 `Ctrl+C`로 종료하세요.

**1. 마이크 확인**

```powershell
.\STT\run.cmd --list-mics
```

`*`가 기본 입력입니다. 내장 마이크가 아니면 아래 명령에 `--mic-device ID`를 붙입니다.

**2. ESP32 없이 마이크 + Whisper + 렌더링만 확인**

```powershell
.\STT\run.cmd --no-device
```

말하면 터미널에 `live`/`FINAL` 문장이 출력되고, 화면 이미지가 `STT/output/oled2_latest.png`에 계속 갱신됩니다.

**3. ESP32 연결, OLED2에 표시**

```powershell
.\STT\run.cmd --model small
```

ESP32가 Wi-Fi로 접속해 `authenticated ESP32-S3` 로그가 나오면 OLED2에 "듣는 중..."이 나타나고 이후 발화가 표시됩니다. 토큰은 환경변수 `VOVI_TOKEN`(기본 `vovi_local_development_42`)이며 펌웨어 설정과 같아야 합니다.

## 주요 옵션

| 옵션 | 기본값 | 설명 |
| --- | --- | --- |
| `--model` | `small` | Whisper 모델. 느리면 `base`, 정확도가 필요하면 `medium` |
| `--compute-type` | `int8` | CPU 추론 정밀도 |
| `--screen` | `1` | `1` = OLED2, `0` = OLED1 |
| `--mic-device` | OS 기본 | `--list-mics`의 ID |
| `--vad-rms` | `0.012` | 발화 시작·종료를 판단하는 RMS 임계값. 조용한 마이크는 낮춥니다 |
| `--silence-sec` | `0.6` | 이 시간 이상 무음이면 한 문장을 확정(FINAL) |
| `--max-sec` | `8.0` | 말이 끊기지 않아도 이 시간마다 확정 |
| `--png ''` | `STT/output/oled2_latest.png` | PNG 저장 끄기 |

## 동작 참고

- 발화 중 약 2초마다 `LIVE`(중간 결과), 무음 후에는 `FINAL`(확정)로 표시합니다.
- OLED에는 가장 최근 발화의 마지막 3줄만 표시합니다. 누적 기록은 터미널 로그에서 확인하세요.
- 언어는 한국어(`ko`)로 고정되어 있습니다(`CPU/pc/backends.py`).
- 첫 실행 시 Whisper 모델을 내려받아 시간이 걸립니다.
- OLED2는 GPIO19/20을 사용합니다. 이 핀은 ESP32-S3 네이티브 USB와 충돌하므로 [CPU 안내](../CPU/README.md)의 펌웨어 항목을 확인하세요.

## 자동 테스트

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s STT\tests -v
```

가짜 ESP32로 인증, 오디오 수신, OLED2 프레임 전송을 검사합니다. 실제 마이크·Whisper·OLED 표시는 포함하지 않으므로 위 단계별 테스트로 확인하세요.
