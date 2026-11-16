# CPU 통합 파이프라인

현재 실물에서 확인한 ESP32 → PC CPU 음성 인식 → OLED 파이프라인의 작업 폴더입니다.

**좌·우는 안경 착용자 기준입니다. MIC1·2 = RIGHT, MIC3·4 = LEFT입니다.** OLED 방향 화살표도 이 기준으로 표시합니다. I²S L/R 슬롯·핀 배선·마이크 번호·STT 입력 순서는 유지합니다.

```text
안경 마이크 4개 → ESP32 → PC 방향 추정 ───────────────────→ OLED 렌더링 → ESP32
노트북 마이크 ───────────→ CPU Whisper 음성 인식 ──────────↗
```

## 실행

`hwsw_integration` 폴더의 일반 PowerShell에서:

```powershell
.\CPU\vovi.cmd setup
$env:VOVI_TOKEN="vovi_local_development_42"
.\CPU\vovi.cmd server --host 0.0.0.0 --backend whisper --model small --compute-type int8 --port 8765 --token $env:VOVI_TOKEN --stt-input laptop
```

이미 의존성이 설치되어 있으면 `setup`은 생략합니다. Whisper를 처음 설치하는 환경에서는 추가로 실행합니다.

```powershell
.\.venv\Scripts\python.exe -m pip install faster-whisper
```

- `--stt-input laptop`: PC 마이크를 STT에 사용, 안경의 네 채널은 방향 추정에만 사용
- `--stt-input weighted`: 안경의 네 채널을 에너지 가중치로 혼합해 단일 Whisper 세션에 전달
- `--stt-input mic1`: 기존 MIC1 단독 입력 (기본값)
- 실행 파일은 CPU 추론을 지정합니다. 기존 루트 `.venv`를 계속 사용합니다.
- `--backend demo`: 실제 음성 인식 없이 연결과 표시만 검사
- 기존 루트 `.\vovi.cmd` 명령도 이 폴더로 연결됩니다.
- 미리보기는 `.\CPU\vovi.cmd preview`, 결과는 `CPU/preview/`입니다.

가중치 혼합은 독립 I²S 버스의 느린 클록 차이를 완만한 리샘플링으로 보정합니다. 초기 수집 시점·음향 지연·위상을 자동 정렬하지 않으며, 큰 잡음이 높은 가중치를 받을 수 있습니다. 실물에서 MIC1 입력과 인식률·지연을 비교해야 합니다.

## 노트북 마이크 선택

실행 중인 기존 서버를 `Ctrl+C`로 종료한 뒤 실행합니다. 기본 입력은 Windows/PortAudio가 선택한 장치이며, 내장 마이크가 아닐 수 있으므로 목록을 확인하세요. 목록 조회는 녹음을 시작하지 않습니다.

```powershell
.\CPU\vovi.cmd server --list-mics
```

예를 들어 내장 마이크의 ID가 `1`이면 서버 명령 끝에 `--mic-device 1`을 추가합니다. ID는 장치 연결 상태에 따라 바뀔 수 있습니다. 이름으로도 지정할 수 있으나 여러 장치와 일치하면 ID를 사용하세요.

```powershell
.\CPU\vovi.cmd server --host 0.0.0.0 --backend whisper --model small --compute-type int8 --token $env:VOVI_TOKEN --stt-input laptop --mic-device 1
```

`sounddevice`로 입력을 받고, 16kHz 직접 입력을 지원하지 않으면 장치 기본 샘플레이트에서 수집해 `soxr` 스트리밍 변환으로 16kHz mono를 만듭니다. 필요하면 `--mic-samplerate 48000`으로 지정합니다. 장치가 stereo만 지원하면 첫 번째 채널을 사용합니다.

마이크는 ESP32 인증 후에만 열리고, 연결 종료 시 닫힙니다. 서버 로그의 `Laptop microphone active`는 선택한 장치와 샘플레이트, `Laptop microphone RMS`는 입력 크기를 표시합니다. 마이크 오류·오버플로 또는 ESP32 오디오 헤더가 5초간 도착하지 않으면 세션을 종료합니다. 자동으로 안경 음성 입력으로 바뀌지는 않습니다.

Windows에서 마이크가 열리지 않으면 설정 → 개인정보 및 보안 → 마이크에서 마이크 접근과 데스크톱 앱 접근을 확인하고, 장치를 점유한 프로그램을 닫아보세요. 대회에서는 노트북 마이크와 안경이 같은 화자의 소리를 듣도록 배치하세요. 방향은 안경 기준이며 자막 화자를 자동으로 식별하거나 방향과 연결하지 않습니다.

API 참고: [sounddevice 입력 스트림](https://python-sounddevice.readthedocs.io/en/latest/api/streams.html), [SoXR 스트리밍 변환](https://python-soxr.readthedocs.io/en/latest/soxr.html).

## 방향 판정 임계값 실험

방향은 착용자 왼쪽인 MIC3·4의 평균 에너지 `PL`, 착용자 오른쪽인 MIC1·2의 평균 에너지 `PR`에 대해 `D = 10*log10((PL+1e-10)/(PR+1e-10))`로 계산합니다. 기본 임계값은 임시값인 3dB입니다. `D > threshold`는 LEFT, `D < -threshold`는 RIGHT, 경계값을 포함한 나머지는 CENTER입니다. 입력 부족·작은 소리는 UNKNOWN이며 중앙 발화와 다릅니다. 기본 이득은 모두 1, 잡음 보정은 모두 0입니다.

```powershell
.\CPU\vovi.cmd server --host 0.0.0.0 --backend whisper --model small --compute-type int8 --token $env:VOVI_TOKEN --stt-input laptop --direction-db 3 --direction-log
```

`Direction estimate=LEFT D=+5.20 dB threshold=+/-3.00 dB` 같은 로그가 약 0.5초마다 출력됩니다. 최근 32개 패킷(256샘플씩 수신 시 약 0.512초)의 채널별 평균 에너지를 사용하며, 두 버스에 각각 8개 패킷이 쌓이기 전에는 UNKNOWN입니다. OLED는 별도 주기로 방향 변경을 반영하므로 로그는 화면 변경 이력이 아니라 계산 결과입니다.

안경 기준 중앙·좌·우 위치에서 같은 거리·음량·문장을 사용해 반복 측정하고, 무음 구간과 위치 이동 후 약 0.5초는 제외합니다. 여러 거리·주변 소음에서도 반복해 중앙 오판과 좌우 인식 누락을 함께 비교하세요. 같은 위치에서 겹치는 창으로 반복 출력한 로그를 독립적인 반복 실험 횟수로 세지는 마세요. 중앙값이 한쪽으로 계속 치우치면 먼저 배치·마이크 이득 차이를 확인합니다. 분포가 겹치면 단일 임계값만으로 완벽히 분리할 수 없습니다.

`--direction-db`로 임계값을 바꾸며 비교하고, 최종 후보는 임계값 결정에 쓰지 않은 별도 발화에서 검증합니다. `--direction-floor`는 무음 제외 기준이며 좌우 판정 임계값과 별개입니다. `--mic-gain`·`--noise-power`를 변경하면 에너지 분포도 바뀌므로 재측정해야 합니다.

## 펌웨어

PC 서버만 이 폴더로 전환하는 경우 ESP32 재업로드는 필요 없습니다. 토큰·PC IP·포트는 기존과 같습니다.

향후 펌웨어를 수정할 때는 ESP-IDF 터미널에서 `CPU/firmware`를 사용합니다. 이전 경로에 종속된 `build/`는 복사하지 않았으므로 이 위치의 첫 빌드는 새로 진행됩니다. 로컬 `sdkconfig`에는 기존 Wi-Fi·토큰 설정이 포함되어 있으니 공유하지 마세요.

펌웨어 CMake 설정은 `main`과 선언된 의존성만 빌드하도록 제한합니다. SSD1306은 자체 I²C 코드로 구동하므로 `esp_lcd`의 RGB LCD 드라이버는 사용하지 않습니다. 이는 Windows 컴파일러가 `esp_lcd_panel_rgb.c`에서 비정상 종료하는 문제를 피하기 위한 구성입니다. `fullclean` 없이 기존 빌드 명령을 다시 실행하면 적용됩니다.

```powershell
cd C:\Users\mnjoo\Desktop\VOVI\hwsw_integration\CPU\firmware
idf.py build
idf.py -p COM4 flash monitor
```

COM 포트는 실제 연결 상태에 맞게 확인하세요. OLED2의 GPIO19/20은 네이티브 USB와 충돌하므로 별도 USB-UART 경로를 사용하거나 핀을 재배치해야 합니다.

## 확인한 범위

사용자 실물 테스트에서 펌웨어 빌드·업로드, Wi-Fi 인증, 데모 자막·표정·좌우 방향, MIC1 실제 음성 전사와 OLED 표시를 확인했습니다. 가중치 혼합과 노트북 마이크 입력은 자동 테스트를 통과했으며 실물 품질 비교가 남아 있습니다. 감정 모델 연동은 아직 없습니다.

루트에서 혼합·서버 테스트 실행:

```powershell
cd CPU
..\.venv\Scripts\python.exe -m unittest discover -s tests -p test_audio_mix.py -v
..\.venv\Scripts\python.exe -m unittest discover -s tests -p test_local_mic.py -v
```
