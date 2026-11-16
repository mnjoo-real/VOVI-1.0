# VoVi 4MIC + 2OLED 개발 시작 가이드

방향은 **안경 착용자 기준 MIC1·2 = RIGHT, MIC3·4 = LEFT**입니다. `PL=(P3+P4)/2`, `PR=(P1+P2)/2`이며 I²S L/R 슬롯 배선은 유지합니다. PC 서버를 재시작하면 적용되며 펌웨어 재업로드는 필요 없습니다.

현재 단계는 **PC 프로그램 및 ESP-IDF 펌웨어 소스 생성 완료 / PC 가상 장치 테스트 완료 / 실물 ESP32 검증 전**입니다.

## 파일별 역할

- `firmware/main/main.c`: ESP32-S3에서 INMP441 4개를 I²S 두 버스로 받아 PCM16 패킷을 만들고 PC로 보냅니다. PC로부터 받은 두 화면 이미지를 OLED1과 OLED2에 씁니다.
- `pc/server.py`: PC 수신 서버. 4개 마이크 중 MIC1을 STT 입력으로 사용하고, MIC1·2 대 MIC3·4의 에너지를 비교해 방향을 추정합니다.
- `pc/backends.py`: 임의 문장 출력 데모, faster-whisper 실제 음성 인식, 기존 VoVi 모델 연결을 지원하는 인터페이스입니다.
- `pc/render.py`: OLED1 한글 전사문과 굵기·기호, OLED2 단색 표정 이모지와 방향 화살표를 각각 128×64 비트맵으로 만듭니다.
- `pc/simulate_device.py`: 실제 ESP32 없이 PC에서 양방향 통신을 테스트합니다.
- `README.md`: 전체 사용 설명과 기술적 한계, 프로토콜, 실물 검증 순서가 상세히 있습니다.

## 1단계: ESP32 연결 없이 화면 테스트

`pc`와 `firmware`가 있는 이 소스 폴더에서 실행합니다. 가상환경 Python을 직접 사용하므로 활성화나 PowerShell 실행 정책 변경이 필요 없습니다:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r pc/requirements.txt
.\.venv\Scripts\python.exe -m pc.preview
```

그러면 `preview/oled1_caption.png`와 `preview/oled2_emotion.png`가 생성됩니다.

## 2단계: ESP32 연결 없이 PC 서버/가상 장치 통합 테스트

PowerShell 터미널 A:

```powershell
$env:VOVI_TOKEN="vovi_local_development_42"
.\.venv\Scripts\python.exe -m pc.server --host 127.0.0.1 --backend demo --token $env:VOVI_TOKEN
```

PowerShell 터미널 B:

```powershell
$env:VOVI_TOKEN="vovi_local_development_42"
.\.venv\Scripts\python.exe -m pc.simulate_device --token $env:VOVI_TOKEN --seconds 4.5
```

결과는 `preview/simulated_oled1.png`, `preview/simulated_oled2.png`입니다. **데모 문장은 실제 STT 결과가 아닙니다.**

## 3단계: ESP32에 펌웨어 업로드

ESP-IDF v5.4.x 개발 환경이 필요합니다. `firmware/`로 이동한 뒤:

```powershell
idf.py set-target esp32s3
idf.py menuconfig
```

`VoVi device settings`에서 Wi-Fi SSID, 비밀번호, **노트북의 로컬 IP**, 포트 `8765`, 32자 이내 인증 토큰, OLED I²C 주소 `0x3C`, 마이크 PCM 변환 설정을 입력합니다. 토큰은 PC 서버의 `--token`과 동일해야 합니다.

그 다음:

```powershell
idf.py build
idf.py -p COM5 flash monitor
```

실제 시리얼 포트가 `COM5`가 아니라면 바꿔야 합니다.

**중요:** 현재 GPIO19(SDA2), GPIO20(SCL2)은 ESP32-S3 네이티브 USB D−/D+와 겹칩니다. 실제 보드에 별도의 USB-UART 업로드 경로가 없다면 OLED2를 일시적으로 분리하거나 핀을 재배치해야 합니다. 보드 모델과 회로를 확인하지 않은 상태로 네이티브 USB와 이 OLED2 배선을 동시에 사용하지 마세요.

## 4단계: 실제 무선 통신

노트북과 ESP32가 같은 신뢰할 수 있는 Wi-Fi에 연결되어야 합니다. Windows의 `ipconfig`에서 Wi-Fi IPv4 주소를 확인하고 이를 ESP32 `menuconfig`의 PC 주소로 입력합니다. PC 방화벽에서 동일 네트워크에 한해 TCP 8765 인바운드를 허용합니다.

서버를 실행합니다.

```powershell
$env:VOVI_TOKEN="ESP32에_입력한_같은_ASCII_토큰"
.\.venv\Scripts\python.exe -m pc.server --host 0.0.0.0 --backend demo --port 8765 --token $env:VOVI_TOKEN
```

ESP32를 리셋하면 초기 OLED 테스트 패턴을 띄운 뒤, 서버 연결 후 OLED1/2에 화면 데이터를 받도록 설계되어 있습니다. **이 부분은 아직 실물 보드에서 검증되지 않았습니다.**

## 5단계: 실제 음성 인식

```powershell
.\.venv\Scripts\python.exe -m pip install faster-whisper
.\.venv\Scripts\python.exe -m pc.server --host 0.0.0.0 --backend whisper --model large-v3-turbo --device auto --port 8765 --token $env:VOVI_TOKEN
```

이 모드는 실제 faster-whisper 음성 전사를 사용합니다. 그러나 포스터의 음절 정렬·F0 매핑·학습한 wav2vec2 SER 및 최종 8개 이모지 선정 맵은 **현재 파일에 원본 코드와 학습 가중치가 없어 자동으로 결합할 수 없습니다.** `pc/custom_adapter_template.py`와 `README.md`를 참고해 기존 VoVi 백엔드를 연동해야 합니다.

## 추가 주의 사항

### 네 마이크 가중치 혼합으로 음성 인식 (실험 기능)

기본 음성 인식 입력은 MIC1입니다. 서버 명령 뒤에 `--stt-input weighted`를 붙이면 네 마이크를 에너지 가중치로 하나의 mono 입력으로 합칩니다. Whisper는 한 개만 사용합니다. ESP32 펌웨어 재업로드는 필요 없습니다.

```powershell
.\.venv\Scripts\python.exe -m pc.server --host 0.0.0.0 --backend whisper --model small --device cpu --compute-type int8 --port 8765 --token $env:VOVI_TOKEN --stt-input weighted
```

서버 로그의 `Mix MIC1..4 weights=[...]`는 MIC1~4의 현재 비중입니다. `--stt-input mic1`은 기존 동작으로 복귀합니다. `--mic-gain`과 `--noise-power`는 혼합에도 적용됩니다. 독립 I²S 클록 차이는 버퍼와 완만한 리샘플링으로 보정하지만 초기 수집 시점·음향 지연·위상은 자동 정렬하지 않습니다. 실물에서 각 마이크의 인식률, 지연과 장시간 안정성을 비교해야 합니다. 큰 잡음도 높은 가중치를 받을 수 있습니다.

- PCB·OLED의 정확한 주소와 해상도, INMP441 PCM 부호·시프트는 실제 장비로 확인해야 합니다.
- 발화 방향의 초기 임계값 3dB는 임시 설정이며, 포스터에서 실제 측정한 임계값이라고 주장하지 않습니다.
- 네 마이크가 하나의 공통 샘플 클록을 사용하는 것은 아닙니다. 음향 에너지에 따른 좌·우 비교이지 시간차 기반 정밀 음원 방향 추정이 아닙니다.
- PC의 모델 RTF와 전체 시스템 지연은 다릅니다. 실제 장비 연결 후 `capture → STT/SER → 통신 → OLED` 지연을 측정해야 합니다.
- Li-Po 충전·승압 및 USB 동시 급전의 안전성은 실물 회로 확인 전 보장할 수 없습니다.
