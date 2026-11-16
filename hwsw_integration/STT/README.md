# STT → OLED2 테스트

노트북 마이크 → STT 엔진(CPU) → ESP32-S3의 **OLED2**에 전사문만 표시하는 테스트입니다. 펌웨어 프로토콜은 `CPU`와 같고, Wi-Fi·TCP 설정이 바뀐 경우에만 다시 올립니다([펌웨어·Wi-Fi](#펌웨어wi-fi)). 엔진별로 폴더가 나뉘어 있고, 표시·ESP32 통신·CLI는 `oled_common.py`를 공유합니다.

```text
노트북 마이크 → 엔진 → 한글 렌더링(128x64, 1bit) → TCP → ESP32 → OLED2
ESP32 마이크 오디오는 수신 후 버립니다. 인식 전에는 점 3개가 하나씩 나타났다 사라지는 로딩 표시를 보여줍니다.
```

| 폴더 | 엔진 | 방식 | 특징 |
| --- | --- | --- | --- |
| `faster-whisper/` | faster-whisper `small` | 발화 단위 | 중간 결과 약 2초마다, 확정은 무음 후 |
| `SenseVoiceSmall/` | SenseVoice-Small int8 (sherpa-onnx) | 발화 단위 | 중간 결과 약 1초마다, 빠름 |
| `zipformer/` | Korean streaming zipformer (sherpa-onnx) | 진짜 스트리밍 | 말하는 동안 글자가 이어서 늘어남 |

모델은 각 폴더 안에 있습니다(`sherpa-onnx-...`). 새 엔진을 추가하려면 `NAME`, `add_args`, `load`, `make_backend`만 있는 `stt_oled2.py`를 만들면 됩니다.

## 실행

`hwsw_integration` 폴더의 PowerShell에서 실행합니다. 포트 8765를 쓰는 다른 서버(`CPU` 등)는 먼저 `Ctrl+C`로 끕니다.

```powershell
.\STT\faster-whisper\run.cmd --no-device     # ESP32 없이: 터미널 로그 + STT\output\oled2_*.png
.\STT\SenseVoiceSmall\run.cmd --no-device
.\STT\zipformer\run.cmd --no-device

.\STT\zipformer\run.cmd                      # ESP32 접속 대기, OLED2에 표시
```

토큰은 환경변수 `VOVI_TOKEN`(기본 `vovi_local_development_42`)이며 펌웨어와 같아야 합니다.

### 마이크 선택 (중요)

Windows 기본 입력(MME)이 소리를 전혀 못 받는 경우가 있습니다. 이때 서버는 정상이고 OLED에는 **점만** 나옵니다. 로그의 `Laptop microphone RMS`가 계속 `0.0000`이면 이 경우입니다.

```powershell
.\STT\SenseVoiceSmall\run.cmd --list-mics
.\STT\SenseVoiceSmall\run.cmd --mic-device 9 --vad-rms 0.004
```

현재 노트북에서는 같은 Intel 마이크 배열이라도 `9`(WASAPI)·`5`(DirectSound)로 열어야 소리가 들어왔고, 입력이 작아(RMS 약 0.005) 기본 `--vad-rms 0.012`로는 무음으로 판단됐습니다. 장치 번호는 연결 상태에 따라 바뀔 수 있으니 `--list-mics`로 다시 확인하세요. 인식이 안 되면 `--vad-rms`를 더 낮추고, 주변 소음에 반응하면 올립니다.

## 공통 옵션

`--screen 1`(OLED2, 기본) / `0`(OLED1), `--hold-sec 3`(전사문 유지 후 점으로 복귀하는 시간), `--idle-step 0.8`(점이 하나씩 바뀌는 간격, 초), `--png ''`(PNG 저장 끄기), `--mic-device`, `--list-mics`, `--no-device`, `--verbose`.

엔진별 옵션은 `--help`로 확인하세요.

- **SenseVoiceSmall:** `--language ko|zh|en|ja|yue|auto`, `--vad-rms`, `--silence-sec`, `--max-sec`, `--partial-sec`, `--no-itn`
- **zipformer:** `--endpoint-silence`(문장 확정까지 무음 시간, 기본 0.8초), `--max-utterance`
- **faster-whisper:** `--model`, `--vad-rms`, `--silence-sec`, `--max-sec`

## 펌웨어·Wi-Fi

Wi-Fi 이름·비밀번호·PC IP·토큰은 펌웨어에 들어 있어서 `CPU/firmware/sdkconfig`의 `CONFIG_VOVI_WIFI_SSID`, `CONFIG_VOVI_WIFI_PASSWORD`, `CONFIG_VOVI_SERVER_IP`를 바꾸고 다시 빌드·플래시해야 적용됩니다. 이 파일은 비밀번호가 들어 있으니 공유하지 마세요.

- **PC IP:** 노트북이 붙은 Wi-Fi 어댑터의 IPv4(`ipconfig`)를 씁니다. VMware·VirtualBox 어댑터 주소가 아닙니다. 공유기가 IP를 바꾸면 다시 확인합니다.
- **대역:** ESP32는 2.4GHz만 지원합니다.
- **방화벽:** 새 네트워크가 "공용"으로 잡히면 8765 포트 수신이 막힐 수 있습니다. 서버 로그에 `incoming connection`이 없으면 먼저 확인합니다.
- **빌드·플래시:** ESP-IDF 터미널에서 `cd CPU\firmware`, `idf.py -p COM4 build flash`. COM 포트는 장치 관리자에서 확인합니다. 플래시 후 시리얼 모니터를 열면 보드가 재시작됩니다.

현재 `sdkconfig`에는 이 테스트용으로 다음이 적용되어 있습니다.

| 항목 | 값 | 이유 |
| --- | --- | --- |
| `CONFIG_LWIP_TCP_SND_BUF_DEFAULT`, `CONFIG_LWIP_TCP_WND_DEFAULT` | 32768 (기존 5760) | 작은 TCP 창에서 오디오 전송이 1~2초씩 멈춰 세션이 1~4초마다 끊겼습니다. 키우니 12~23초로 늘었습니다. |
| Wi-Fi BA 창·수신 버퍼 | 16 / 16·64 | 위와 같은 목적의 튜닝 |
| 오디오 큐 | 64패킷, `TCP_NODELAY` | 일시적인 정체 흡수 |
| `CONFIG_VOVI_RECONNECT_ON_DROP` | **꺼짐** | 오디오 패킷이 밀려도 세션을 끊지 않고 오디오만 버립니다. 이 테스트는 ESP32 오디오를 쓰지 않으므로 문제 없습니다. |

**주의:** `VOVI_RECONNECT_ON_DROP`을 끈 펌웨어는 4채널 방향 추정을 하는 `CPU` 서버와 맞지 않습니다. `CPU` 서버는 오디오가 끊기면 세션을 에러로 끝냅니다. 그쪽을 쓸 때는 `sdkconfig`에서 `CONFIG_VOVI_RECONNECT_ON_DROP=y`로 되돌리고 다시 플래시하세요.

펌웨어는 세션이 끝날 때 `Session end state: display_alive=… wifi_ready=… dropped_delta=…`를 시리얼에 남깁니다. `dropped_delta`가 크면 Wi-Fi 정체로 오디오가 밀린 것입니다. 끊김 원인을 확인했을 때 이 값을 보세요.

## 문제 해결

| 증상 | 원인·확인 |
| --- | --- |
| OLED에 **점만** 나옴 | 연결·화면은 정상. 마이크 입력이 0입니다. `Laptop microphone RMS`를 보고 `--mic-device`·`--vad-rms`를 조정하세요. |
| 서버에 `incoming connection`이 없음 | PC IP·SSID·비밀번호 불일치, 5GHz 전용 Wi-Fi, 방화벽 |
| `rejected` 로그 | 토큰 불일치, 또는 이전 세션이 아직 열려 있음 |
| 접속은 되는데 몇 초마다 재접속 | Wi-Fi 정체. 위 TCP 튜닝이 적용된 펌웨어인지 확인 |
| 서버 시작 시 포트 사용 오류 | 다른 서버(`CPU`, 이전 `STT` 실행)가 8765를 쓰는 중. 종료하세요. |
| OLED2만 안 나옴 | GPIO19/20이 네이티브 USB 핀과 겹칩니다. USB를 빼고 배터리로 확인해 보세요. |

## 알아둘 점

- zipformer 한국어 모델은 띄어쓰기 없이 출력합니다(예: `생각을하면서살면훨씬편할거야.`). SenseVoice는 음절 사이에 공백이 들어가기도 합니다(`조 금만 생각 을 하 면서`). 모델 출력 그대로이며 후처리하지 않았습니다.
- OLED에는 가장 최근 발화의 마지막 몇 줄만 표시합니다. 누적 기록은 터미널 로그에서 확인하세요.
- OLED2는 GPIO19/20을 사용하며 ESP32-S3 네이티브 USB와 충돌할 수 있습니다. [CPU 안내](../CPU/README.md) 참고.

## 자동 테스트

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s STT\tests -v
.\.venv\Scripts\python.exe -m unittest discover -s STT\faster-whisper\tests -v
```

가짜 ESP32로 인증·오디오 수신·OLED2 프레임 전송만 검사합니다. 실제 마이크·OLED 표시는 위 실행으로 확인하세요.

## SenseVoice + Ahn 스타일

```powershell
.\STT\SenseVoiceSmall\run_ahn.cmd --no-device --verbose
```

`SenseVoiceSmall/ahn_oled2.py`는 기존 SenseVoice 엔드포인팅에 `Ahn/` 스타일 엔진을 붙입니다. 중간 결과는 원문 그대로, 확정 발화만 피치·RMS·길이·간격으로 `~` `!` `…`를 붙여 OLED에 표시합니다(색·굵기는 계산해 `--verbose` 로그에만 출력). SenseVoice는 토큰 시작 시각만 주고 음절 정렬이 없어 모든 단어가 `word_fallback`이며, 단어 끝 시각은 추정값입니다([Ahn 안내](../Ahn/README.md)). 20단어 정도 말해야 warmup이 끝나 마커가 나타납니다.
