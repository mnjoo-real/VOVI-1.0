# ESP32-S3 실시간 자막 하드웨어 구현 가이드

이 문서는 Codex가 ESP32-S3 펌웨어와 PC 연결 코드를 구현할 때 참고하는 길잡이다. 현재 회로를 유지하면서 기존 VoVi live caption 분석을 재사용하는 것을 기본 방향으로 한다.

**현재 상태:** 회로 문서와 기존 Python live 코드를 읽고 정리한 설계안이다. 장치 연결 서버, 펌웨어, OLED 자막 출력은 아직 이 문서만으로 구현 완료된 것이 아니다. 실제 보드 동작이나 성능도 검증하지 않았다.

## 1. 구현 전 읽을 자료

- [현재 배선 회로](ESP32S3_4MIC_2OLED_circuit.html): GPIO와 전원 연결의 기준.
- [VoVi README](../voice-visualization/voice-visualization/README.md): 시스템 목적, canonical transcript, 연구 조건과 현재 상태. 초기 milestone의 미구현 설명은 당시 상태이므로 최신 상태 설명과 실제 코드를 함께 확인한다.
- [VoVi AGENTS.md](../voice-visualization/voice-visualization/AGENTS.md): 해당 프로젝트 코드를 작업할 때 적용되는 지침.
- [Live 구현 문서](../voice-visualization/voice-visualization/docs/ahn-live.md): 논문 규칙, live에서의 변경점, 지연과 품질 한계.
- [원 논문](../voice-visualization/voice-visualization/papers/Visualizing%20speech%20styles%20in%20captions%20for%20deaf%20and%20hard-of-hearing%20viewers.pdf): caption 구현을 변경할 때의 주 참고 자료. 로컬 파일이며 다른 checkout에는 없을 수 있다.
- [Live 분석](../voice-visualization/voice-visualization/backend/live.py), [현재 HTTP 서버](../voice-visualization/voice-visualization/scripts/serve_live.py), [Live 설정](../voice-visualization/voice-visualization/config/live.yaml).

새 작업에서는 이 문서의 설계안과 실제 코드 상태가 일치하는지 먼저 확인한다.

## 2. 확인된 회로 구조

### 마이크: INMP441 4개, I²S 스테레오 입력 2개

물리적인 방향은 **안경 착용자 기준 MIC1·2 = RIGHT, MIC3·4 = LEFT**이다. 아래 표의 I²S LEFT/RIGHT는 전기적 슬롯 선택이며 물리적인 좌우 위치가 아니다. `PL=(P3+P4)/2`, `PR=(P1+P2)/2`로 방향을 계산한다.

| 입력 그룹 | SCK/BCLK | WS/LRCLK | SD → ESP32 DIN | I2S LEFT slot | I2S RIGHT slot |
| --- | --- | --- | --- | --- | --- |
| Mic1·2 | GPIO4 | GPIO5 | GPIO6 | Mic1: L/R → GND | Mic2: L/R → 3.3V |
| Mic3·4 | GPIO12 | GPIO11 | GPIO10 | Mic3: L/R → GND | Mic4: L/R → 3.3V |

각 쌍은 SCK, WS, SD를 공유하며 L/R 설정으로 좌우 슬롯을 나눠 사용한다. ESP32가 클록을 출력하고 마이크의 SD 데이터를 수신한다. 두 스테레오 스트림을 분리하면 네 마이크 채널을 얻는다.

ESP32-S3는 I²S 주변장치 두 개를 제공한다. INMP441 데이터는 24bit signed이며 스테레오 프레임마다 64 SCK가 필요하다. 초기 설정은 **Philips I²S, 좌우 32bit 슬롯, 16kHz**를 기준으로 검토한다. 드라이버의 수신 정렬을 실제 데이터로 확인하고, 유효 24bit의 부호와 비트 위치를 검증한 뒤 PCM으로 변환한다. 확인 없이 고정 shift 값을 넣지 않는다.

참고: [Espressif I²S 문서](https://docs.espressif.com/projects/esp-idf/en/release-v5.4/esp32s3/api-reference/peripherals/i2s.html), [INMP441 데이터시트](https://invensense.tdk.com/wp-content/uploads/2015/02/INMP441.pdf).

### OLED: 별도 I²C 버스 2개

| 화면 | SDA | SCL | 회로 문서의 원래 용도 |
| --- | --- | --- | --- |
| OLED1 | GPIO17 | GPIO18 | Mic1·2 값 표시 |
| OLED2 | GPIO19 | GPIO20 | Mic3·4 값 표시 |

OLED 컨트롤러, 해상도, I²C 주소, 컬러 지원 여부는 회로 문서만으로 알 수 없다. SSD1306이나 128×64라고 확정하지 않는다. 각각의 버스를 초기화하고 장치 주소를 확인한다.

**GPIO19/20은 ESP32-S3 native USB와 겹친다.** 현재 OLED2 배선을 유지하는 경우 native USB 데이터 통신과 함께 사용할 수 있다고 가정하지 않는다. 보드에 별도 USB-UART가 있는지 확인하고 업로드·디버깅 경로를 정한다. Native USB가 필요하면 사용 가능한 GPIO를 확인한 뒤 OLED2 배선과 핀맵을 함께 변경한다.

참고: [Espressif GPIO 문서](https://github.com/espressif/esp-idf/blob/master/docs/en/api-reference/peripherals/gpio/esp32s3.inc).

### 전원

```text
Li-Po 3.7V nominal
 → TP4056 B+/B−
 → TP4056 OUT+/OUT−
 → MT3608 VIN+/VIN−
 → MT3608 VOUT 약 5V
 → ESP32 VIN/5V

ESP32 3.3V → 마이크 4개 + OLED 2개
공통 GND  → 모든 장치
```

MT3608 출력은 ESP32 연결 전에 측정한다. 배터리나 승압 출력을 ESP32의 3.3V 핀에 직접 연결하지 않는다. 실제 보드 전원 회로를 확인해 배터리 전원과 USB 전원을 동시에 연결하는 조건을 판단한다. Wi-Fi 송신과 OLED 동작 중 전압 강하·리셋도 확인한다.

## 3. 권장 시스템 구조

**ESP32는 수집·통신·표시를 맡고, PC는 기존 Python 모델과 분석을 실행한다.** 기존 faster-whisper와 한국어 CTC 모델을 ESP32에서 직접 실행하는 것을 초기 범위로 잡지 않는다.

```text
INMP441 ×4
  ↓ I²S 두 스트림 / DMA
ESP32-S3: 채널 분리 + PCM 패킷 생성
  ↓ Wi-Fi WebSocket / binary audio
PC: 장치 연결 서버
  ↓ 채널 선택 + mono float32 변환
기존 LiveSession.feed()
  ↓ partial / final + 단어 시간 + 시각화 정보
PC: OLED 렌더러
  ↓ 화면 비트맵 + 표시 시점
ESP32-S3: 표시 큐 → OLED ×2
```

Wi-Fi WebSocket은 권장 설계이며 현재 구현된 transport가 아니다. 오디오 수집, 네트워크 송수신, OLED 갱신을 분리하고, 추론 응답을 기다리는 동안에도 DMA 수집이 계속되도록 한다. 큐 용량과 overflow 동작을 명시한다.

## 4. 기존 live 코드와 연결하는 방법

확인 시점의 기존 경로는 브라우저 AudioWorklet → mono PCM → 16kHz resampling → 로컬 HTTP → `LiveSession` → 브라우저 자막이다.

- `LiveSession.feed(samples, sequence, final=False)`에 16kHz mono float32 배열을 전달한다.
- 현재 `config/live.yaml`의 청크는 0.5초다. 펌웨어의 전송 패킷 크기와 분석 청크 크기는 별도로 두고 PC에서 모을 수 있다.
- partial은 수정 가능한 임시 텍스트이고, final은 단어 시간·음절 또는 단어 fallback·스타일 정보를 포함한다.
- ASR 결과와 canonical transcript는 Only STT와 Ahn 표시가 공유한다. 표시 조건마다 별도 STT를 실행하지 않는다.
- 정렬 실패 시 기존 word fallback을 유지한다. 비례 분할로 음절 시간을 만들지 않는다.

현재 `serve_live.py`는 `127.0.0.1`에만 bind하고 Host·Origin을 제한하며 단일 세션을 처리한다. ESP32가 LAN으로 직접 접근할 수 있는 서버가 아니다.

**장치용 서버를 추가해 `LiveSession`을 재사용하는 방식을 우선 검토한다.** 기존 브라우저 서버의 접근 제한을 무작정 해제하지 않는다. 장치 서버에는 LAN bind 설정, 세션 인증, 순서 검증, 입력 크기 제한, 연결 종료와 재시작 처리를 둔다. 추론 실행은 직렬화하고 네트워크 수신과 분리한다. 모델은 로드 후 재사용하며 청크마다 다시 로드하지 않는다.

## 5. 오디오 패킷과 시간 기준

초기 연결 검증은 **한 마이크 채널의 16kHz PCM16 little-endian**으로 진행한다. PC에서 signed PCM을 float32로 변환하고 기존 분석에 전달한다. 송신 PCM이 16bit라면 일반적으로 32768로 나눠 정규화하되, 마이크 원시 데이터의 변환·게인은 별도로 검증하고 기록한다.

장치 프로토콜에는 다음 정보가 필요하다. 필드 이름과 실제 바이너리 레이아웃은 구현 시 버전 있는 명세로 확정한다.

| 정보 | 목적 |
| --- | --- |
| protocol version, device/session ID | 호환성과 세션 구분 |
| sequence | 누락·중복·순서 오류 감지 |
| sample rate, sample format, channel map | 정확한 PCM 해석 |
| first sample index, samples per channel | 수집 오디오의 시간 재구성 |
| payload length | 패킷 검증 |

16kHz PCM16의 payload 전송량은 mono 약 32KB/s, 네 채널 약 128KB/s다. 패킷·네트워크 오버헤드는 별도다. JSON 숫자 배열이나 base64 대신 바이너리 PCM을 사용한다.

시간은 네트워크 도착 시각보다 **수집 샘플 번호**를 기준으로 관리한다. 누락된 음성을 조용히 이어 붙이면 단어 시간과 pause가 왜곡된다. 누락·overflow는 명시적으로 보고하고 세션 중단 또는 새 세션 시작 정책을 둔다. 무음 삽입도 명시된 정책 없이 수행하지 않는다.

## 6. 네 마이크 활용 전략

초기 목표는 하나의 주 화자를 위한 하나의 canonical transcript다. 네 채널을 곧 네 화자라고 해석하거나 네 STT 세션부터 실행하지 않는다.

1. 한 채널로 수집 → PC 분석 → OLED 출력을 먼저 완성한다.
2. 네 채널별 RMS, noise floor, clipping을 확인한다.
3. 명료한 채널을 선택해 하나의 `LiveSession`에 공급한다.
4. 채널 선택은 가능하면 발화 사이에 수행하고 선택·게인 변경을 기록한다.

단순 최대 RMS는 잡음을 고를 수 있다. 채널별 감도·잡음 보정을 거쳐 선택 기준을 정한다. RMS를 자막 굵기로 사용하므로 임의 AGC나 채널 변경이 실제 발화 강도 표현을 왜곡할 수 있다. 처리 설정과 원시 특징의 관계를 남긴다.

두 I²S 그룹은 별도 클록 배선이다. 그룹 간 샘플 정렬과 장시간 drift를 확인하기 전에는 네 채널이 동기화되었다고 가정하지 않는다. 빔포밍·방향 추정에는 동기화, 마이크 간격·배치, 보정이 추가로 필요하다. 화자 분리는 초기 구현 범위에서 제외한다.

## 7. OLED 자막 렌더링

### 초기 권장: PC가 비트맵 생성, ESP32가 표시

PC에서 한글 글꼴, 줄바꿈, 기호와 굵기를 렌더링하고 화면 비트맵을 보내면 ESP32에 큰 한글 글꼴을 넣지 않아도 된다. 글꼴은 로컬에서 사용할 수 있도록 준비한다.

예를 들어 **128×64 단색 OLED인 경우에만** 화면 하나의 1bit framebuffer는 1,024바이트다. 실제 컨트롤러에 맞는 비트·페이지 배열을 검증하고 double buffering 또는 동등한 방식으로 화면 찢어짐을 줄인다. 화면 갱신이 오디오 수집을 막지 않도록 한다.

대안은 UTF-8 텍스트와 스타일을 ESP32로 보내 로컬에서 렌더링하는 방식이다. 이 경우 한글 glyph 범위, 글꼴 저장 공간, 굵기, 줄바꿈 처리가 추가로 필요하다. 최초 구현은 비트맵 방식으로 시작하는 것을 권장한다.

### 화면 역할 제안

| 화면 | 초기 자막용 역할 |
| --- | --- |
| OLED1 | 빠르게 갱신되는 partial 자막 |
| OLED2 | final 자막과 `~`, `!`, `…`, 지원 가능한 굵기·paint-on |

이는 회로 문서의 원래 마이크 값 표시 역할에서 자막용으로 바꾸는 **설계 제안**이다. 실제 해상도와 사용 목적에 맞게 확정한다. 작은 화면의 페이지 길이를 브라우저의 문자 수 설정에서 그대로 가져오지 말고 glyph 폭으로 계산한다. canonical text는 유지하면서 표시 페이지만 나눈다.

### Ahn 표현을 하드웨어에 적용할 때

| 표현 | 적용 방법 / 한계 |
| --- | --- |
| Extension `~` | 기존 결과를 사용해 해당 음절 뒤에 표시 |
| Emphasis `!` | 강조 음절이 여러 개여도 단어 끝에 하나만 표시 |
| Pause `…` | 기존 분석 결과와 separator 규칙을 사용 |
| Paint-on | 확정 단어의 실제 시작 간격을 사용. 일정 속도 타자 효과로 대체하지 않음 |
| Pitch → color | 컬러 화면이 필요. 단색 화면은 원래 매핑을 재현할 수 없음 |
| RMS → weight 300/500/700/900 | 실제 해상도에서 구별 가능한지 확인. 단순 픽셀 팽창이 네 글꼴 weight와 같다고 주장하지 않음 |

Pitch 화살표 등 대체 표현을 추가한다면 원 논문 재현과 구분해 하드웨어용 변형으로 문서화한다. 연구 조건 비교에서는 지원하지 못하는 표현을 지원한 것처럼 보고하지 않는다.

final paint-on은 이미 지난 수집 시각을 ESP32 현재 시각과 직접 비교하지 않는다. 새 표시 시작점에 상대 단어 간격을 매핑한다. PC에서 화면과 상대 표시 시점을 미리 보내고 ESP32의 monotonic clock으로 갱신하는 구성을 권장한다. 세션·발화 ID와 revision을 사용해 partial을 교체하고 오래된 화면을 배제한다.

## 8. 실시간 처리의 현재 한계

기존 live 문서의 저장된 CPU benchmark는 8초 음성에 다음 결과를 기록한다.

| 설정 | 처리 시간 | RTF |
| --- | --- | --- |
| small + pYIN | 47.33초 | 5.92 |
| base + warmed YIN | 18.62초 | 2.33 |

이는 기존 기록이며 이번 하드웨어 분석에서 새로 측정한 값이 아니다. 두 결과는 여러 설정과 warmup 상태가 달라 단일 요인의 속도 개선 증거로 해석하지 않는다. RTF 1 초과는 지속 입력에서 처리 지연이 누적될 수 있음을 뜻한다.

현재 설정에는 0.6초 silence endpoint, 8초 발화 상한, 3초 partial 간격이 있다. Ahn final은 발화 확정·추론 후 원래 단어 간격을 재생한다. **발화 속도 표현은 유지하지만 현재 화자의 입 움직임과 동기화되는 구조는 아니다.**

장치 연결 후에는 별도로 다음을 측정한다.

- 수집부터 첫 partial 표시까지의 지연.
- 발화 종료부터 final 표시까지의 지연.
- ASR·정렬·특징 분석·전송·화면 갱신의 단계별 비용.
- 긴 지속 입력에서 큐가 계속 증가하는지, PCM 누락이나 reset이 있는지.

모델 크기, partial 빈도, GPU 사용, 선택적 word-only 경로 등을 명시적으로 비교한다. Word-only를 사용하는 경우 음절 수준 분석을 수행했다고 보고하지 않는다. 감정 분석은 초기 장치 연결 범위에 넣지 않고 필요할 때 비용과 표시 방법을 별도로 검토한다.

Milestone 6.5 사람 청취 검증은 여전히 deferred이며 품질 승인 상태가 아니다. 하드웨어 구현을 이유로 기존 정렬 허용치나 recovery 정책을 변경하지 않는다.

## 9. 권장 코드 구성

아래는 새 구현을 위한 제안이며 이미 존재하는 파일 목록이 아니다. 기존 구조와 도구를 확인해 적절히 조정한다.

```text
hardware/
  README.md
  ESP32S3_4MIC_2OLED_circuit.html
  firmware/
    # 프로젝트 설정과 선택한 ESP-IDF 버전
    # 핀맵 / I²S DMA 수집 / transport / OLED / 표시 큐

voice-visualization/voice-visualization/
  scripts/serve_device.py         # 장치 서버 실행과 설정
  backend/device_transport.py    # 패킷, 세션, PCM 변환, 입력 큐
  backend/oled_renderer.py        # 한글 배치, 비트맵, 표시 스케줄
  config/device.yaml             # 서버·장치·표시 관련 설정
```

ESP-IDF를 우선 검토하되 저장소에 기존 펌웨어 환경이 생기면 그 환경을 먼저 확인한다. 모델 분석 로직을 펌웨어나 장치 서버에 복제하지 않는다. 오프라인 timeline과 기존 replay 동작을 유지하고, 장치 프로토콜은 별도 버전으로 관리한다.

## 10. 구현 순서와 완료 기준

### 단계 1: 실제 장치 확인

- 보드 모델, Flash·PSRAM 용량, 업로드 경로 확인.
- OLED 컨트롤러·해상도·색상·주소 확인.
- 두 OLED에 구별되는 패턴을 표시.
- 네 마이크의 좌우 슬롯과 채널 대응을 확인하고 PCM을 청취.
- clipping, 부호·비트 정렬, 전원 안정성을 확인.

완료 기준: 핀맵과 실제 채널·화면 대응이 확인되고 수집 음성이 정상이다.

### 단계 2: 최소 end-to-end 연결

한 채널 → Wi-Fi → PC PCM 변환 → 기존 `LiveSession` → plain 한글 자막 비트맵 → OLED를 완성한다. 모델 warmup 후 수집을 시작하며 종료 시 남은 청크와 발화를 flush한다.

완료 기준: 실제 한국어 발화를 인식해 OLED에 표시하고, 종료·재시작·연결 끊김을 처리한다.

### 단계 3: 지속 처리 성능

partial/final 지연과 장시간 큐 증가를 측정한다. 추론 중에도 오디오 수집이 유지되는지 확인하고 모델·분석 설정을 조정한다.

완료 기준: 목표 사용 시간과 입력 조건에서 지연·누락·overflow 결과를 기록한다. 짧은 데모 성공만으로 지속 실시간 처리를 통과 처리하지 않는다.

### 단계 4: Ahn 표시

같은 canonical 결과에서 기호·굵기·paint-on을 렌더링한다. 실제 화면의 지원 범위를 문서화하고 partial 수정과 final 중복 표시를 방지한다.

완료 기준: canonical text가 보존되고 단어 시간에 따른 표시와 기존 fallback이 유지된다.

### 단계 5: 네 채널 확장

네 채널 수집·품질 분석·감도 보정·발화 경계에서의 채널 선택을 추가한다. 방향 추정이나 다중 화자 처리 요청이 있다면 별도 단계로 설계한다.

완료 기준: 채널 선택과 변경 이력이 추적되며, 변경 때문에 transcript·시간·RMS 해석이 조용히 왜곡되지 않는다.

## 11. Codex 작업 원칙

- 첫 목표는 **한 마이크로 말하면 PC 분석을 거쳐 OLED에 한글 자막이 뜨는 경로**다.
- 회로와 보드에서 확인한 사실, 가정, 구현 제안을 구분해 기록한다.
- GPIO 변경 시 회로 문서·핀맵·펌웨어 설정을 함께 맞춘다.
- empirical threshold, 게인, queue 제한을 이름 있는 설정으로 관리한다.
- transport 검증은 PCM 부호·스케일, 순서·누락, reconnect, final flush를 중심으로 수행한다.
- renderer 검증은 실제 한글 glyph, 줄바꿈, 화면 배열, revision 교체, 단어 표시 시점을 확인한다.
- synthetic 테스트는 실제 음성 인식 품질이나 사람 청취 검증으로 보고하지 않는다.
- 구현 후 이 README에 실제 실행 방법, 필요한 모델·글꼴, 프로토콜, 확인한 장치 사양과 측정 결과를 갱신한다.
