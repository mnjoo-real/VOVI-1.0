# VoVi CPU / GPU 작업 폴더

앞으로 CPU 전용 파이프라인은 `CPU/`, Colab GPU 연동 파이프라인은 `GPU/`에서 개발합니다.

방향은 **안경 착용자 기준**이며 **MIC1·2 = RIGHT, MIC3·4 = LEFT**입니다. PC 서버 재시작으로 적용되며 펌웨어 재업로드는 필요 없습니다. 이전 기준으로 저장한 MIC CSV는 원본을 보존하고 새 기준 분석에서 제외합니다.

| 위치 | 역할 | 현재 상태 |
| --- | --- | --- |
| `CPU/` | ESP32 수신 → PC CPU 음성 인식 → OLED | 실행 가능한 기존 코드와 가중치 혼합 옵션 |
| `GPU/` | ESP32 수신 → Colab GPU 추론 → OLED | 설계 문서, 구현 예정 |
| `MIC/` | 방향 임계값 측정·분석 | 실험별 마이크 CSV는 `MIC/data/`에 저장 |
| `.venv/` | 기존 PC Python 실행 환경 | CPU에서 계속 사용 |
| `VoVi_ESP32_Dual_OLED_v0.1/` | 기존 원본 및 빌드 결과 | 이전 실행·업로드 경로 보존 |

## CPU 실행

현재 `hwsw_integration` 폴더의 일반 PowerShell에서:

```powershell
$env:VOVI_TOKEN="vovi_local_development_42"
.\CPU\vovi.cmd server --host 0.0.0.0 --backend whisper --model small --compute-type int8 --port 8765 --token $env:VOVI_TOKEN --stt-input laptop
```

이미 실행 중인 기존 PC 서버가 있으면 먼저 해당 창에서 `Ctrl+C`로 종료합니다. 기존 루트 `.\vovi.cmd`도 CPU 실행 파일로 연결됩니다. 펌웨어 재업로드는 필요 없습니다.

추가 의존성은 `.\CPU\vovi.cmd setup`으로 설치합니다.
`--stt-input laptop`은 노트북 마이크로 STT를 수행하고 안경의 네 마이크는 방향 추정에 사용합니다. `.\CPU\vovi.cmd server --list-mics`로 장치 목록을 확인하고 필요하면 `--mic-device ID`를 붙이세요. 기존 입력은 `--stt-input mic1` 또는 `--stt-input weighted`로 선택합니다.

설치·펌웨어·검사 방법은 [CPU 안내](CPU/README.md), Colab 연동 계획은 [GPU 안내](GPU/README.md), 방향 임계값 실험은 [MIC 안내](MIC/README.md)를 참고하세요. 이후 소스 수정은 새 작업 폴더에서 진행하고 기존 원본은 비교용으로 유지합니다.
