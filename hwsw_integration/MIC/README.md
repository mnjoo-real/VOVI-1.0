# 방향 판정 임계값 측정

측정·분석 코드는 이 폴더, 실제 측정 CSV는 `MIC/data/<실험ID>/`에 저장합니다. `CPU`의 방향 추정기와 ESP32 Wi-Fi 프로토콜을 사용합니다. 2026-10 펌웨어(Wi-Fi 정체 시 연결을 끊지 않고 오래된 오디오를 버림)가 필요합니다.

**방향 기준: 안경 착용자의 MIC1·2 = RIGHT, MIC3·4 = LEFT.** `PL=(P3+P4)/2`, `PR=(P1+P2)/2`로 계산하며 양수 D는 LEFT, 음수 D는 RIGHT입니다. I²S 슬롯의 L/R 선택은 그대로 유지합니다.

새 CSV·메타데이터에는 `direction_frame=wearer_mic12_right_mic34_left_v1`, 마이크별 CSV에는 `wearer_side`를 기록합니다. 기존 실험의 CSV와 라벨은 자동 반전하지 않습니다. 기존 `direction_frame`이 없거나 다른 실험은 경고 후 분석에서 제외합니다. 기존 데이터를 재사용하려면 실제 발화 위치의 라벨 기준부터 확인해야 하므로, 우선 새 기준으로 다시 측정하세요.

## 측정

먼저 실행 중인 CPU 서버를 `Ctrl+C`로 종료합니다. 측정 프로그램이 같은 TCP 8765 포트를 사용합니다. 배터리 전원으로 켜 둔 ESP32가 자동으로 접속하며 COM4는 필요 없습니다. PC 주소·Wi-Fi·인증 토큰은 기존 설정과 같아야 합니다. 측정 중에는 STT 대신 실험 라벨과 방향을 OLED에 표시합니다.

프로젝트 루트의 일반 PowerShell에서, **먼저 그 자리의 소음으로 noise profile을 만든 뒤** 같은 프로필로 측정합니다.

```powershell
$env:VOVI_TOKEN="vovi_local_development_42"
# 1) 아무도 말하지 않는 상태로 소음 녹음 → 프로필 생성 (장소·소음이 바뀌면 다시)
.\MIC\run.cmd record --label NOISE --distance 1 --seconds 15 --no-oled --save-raw --output MIC\data\15sec_hp --note "noise"
.\MIC\run.cmd noise_profile --data MIC\data\15sec_hp
# 2) 같은 프로필로 측정
.\MIC\run.cmd record --label CENTER --distance 1 --seconds 15 --no-oled --save-raw --output MIC\data\15sec_hp --noise-profile MIC\data\15sec_hp\noise_profile.json --note "d1 t1"
```

명령은 한 번에 한 줄씩 실행하고, 실행 전에 발화 위치를 바꾸세요. 연결 후 1초 준비 구간을 제외하고 `--seconds`만큼 수집합니다. 소리는 녹음한 문장("안녕하세요" 반복)을 스피커로 같은 음량·안경 높이에서 쉬지 않고 재생하는 것을 권장합니다. 일정한 톤(단일 주파수)은 방 반사로 좌우 차이가 왜곡되므로 쓰지 마세요. 직접 말하는 실험은 `--split validation`으로 따로 모으세요.

방향 에너지는 기본으로 150Hz 고역통과 후 계산합니다(`--highpass`, 0이면 끔). 조용한 방 에너지의 65~96%가 80Hz 이하 저주파 잡음이어서 필터 없이는 말소리보다 잡음을 비교하게 됩니다. 필터를 거친 말소리는 RMS 약 0.002~0.005로 작아지므로, 무음 기준(`--floor`)은 noise profile에서 정합니다(아래). 필터·floor·noise power·gain이 다른 실험은 분석에서 섞이지 않습니다. 위치는 **안경 기준**입니다. 정해진 문장·음량·거리를 유지하고 각 방향에서 여러 독립 실험을 반복하세요. `--angle`로 각도를 남길 수 있으며, 각도 부호 기준은 `--note`에 적으세요. `NOISE` 라벨은 발화 없이 대회장 주변 소음을 측정할 때 사용합니다.

연결이 반복해서 끊기면 같은 명령에 `--no-oled`를 붙여 비교할 수 있습니다. 이는 OLED 렌더링·화면 전송을 생략해 원인을 좁히는 진단 옵션이며, 마이크 수신·에너지 계산·CSV 기록은 유지합니다. 화면은 기존 표시를 유지하고 물리적으로 OLED 전원을 끄지는 않습니다. 펌웨어 재업로드는 필요 없습니다. 결과의 `metadata.json`에 `oled_updates`가 기록됩니다. 이 모드의 성공만으로 전원·Wi-Fi·OLED 중 하나를 원인으로 확정할 수는 없습니다.

별도 검증 발화는 다음처럼 수집합니다. 검증에도 LEFT·CENTER·RIGHT를 모두 포함하고 여러 거리·소음 조건을 사용하세요.

```powershell
.\MIC\run.cmd record --label CENTER --distance 1 --seconds 30 --split validation
```

수집 시간은 두 I²S 버스의 수신 샘플 수를 기준으로 하며, 기본 약 0.5초 간격으로 최근 최대 32개 패킷(약 0.512초)의 통계를 기록합니다. 두 버스는 독립 클록이므로 공통 시점의 정밀 동기화 측정이 아닙니다. 창이 겹치거나 같은 발화에서 나온 여러 행을 독립 실험 횟수로 세지 마세요.

## 저장 파일

| 파일 | 내용 |
| --- | --- |
| `MIC1.csv` ~ `MIC4.csv` | 마이크별 원시 정규화 에너지, 이득 적용 에너지, 잡음 보정 에너지·RMS, peak, 클리핑 비율, 샘플 인덱스 |
| `direction.csv` | PL·PR·D(dB), 무음 제외 여부, 현재 임계값 판정, 정답 라벨 |
| `metadata.json` | 거리·각도·메모, 보정 설정, calibration/validation 구분, 완료 상태 |

CSV는 UTF-8 BOM을 사용합니다. 이는 **방향 임계값용 에너지 통계이며, 원시 음성 파형은 `--save-raw`를 지정한 경우에만 별도 저장합니다.** 라벨은 사용자가 지정한 실제 발화 위치이며 자동 추정 결과가 아닙니다. 토큰·Wi-Fi 비밀번호는 데이터에 저장하지 않습니다. 중단된 실험은 불완전 상태로 보존하고 분석에서 제외합니다.

**오디오 공백:** 2.4GHz Wi-Fi가 1~2초 정체되면 ESP32가 가장 오래된 오디오를 버리고 연결을 유지합니다. 녹음은 계속되며, 공백은 `metadata.json`의 `gaps`(버스·위치·길이)와 `gap_total_s`에 기록되고 화면에 `[gap]`으로 표시됩니다. 공백 직후에는 그 버스의 측정 창을 새로 채운 뒤 다음 행을 기록합니다. 순서가 뒤바뀌거나 중복된 패킷은 여전히 실험을 중단합니다. `gap_total_s`가 큰 실험은 다시 측정하는 것이 좋습니다. 시뮬레이터를 사용할 때는 반드시 `--source simulator`를 붙이세요. 실제 데이터로 자동 간주하지 않도록 분석에서 제외합니다.

## 원시 PCM 저장 (선택)

`record`에 `--save-raw`를 붙이면 ESP32가 보낸 PCM16 샘플을 메모리에 모았다가 **수신이 끝난 뒤** 마이크별 `MIC1_raw.csv`~`MIC4_raw.csv`(sample_index, time_s, pcm16, normalized, phase)와 들어볼 수 있는 `MIC1.wav`~`MIC4.wav`(준비 구간 제외)로 내보냅니다. 실시간 수신 중에는 CSV 변환을 하지 않습니다. 총 길이(준비 구간 포함)는 300초 이하, 메모리는 128MB로 제한합니다. 장치가 버린 구간은 시간축을 유지하도록 0으로 채우고 CSV의 `phase`를 `gap`으로 표시합니다(`metadata.json`의 `raw_gap_frames`). 값은 PC 이득·잡음 보정 전의 PCM이며, 두 I²S 버스는 샘플 동기화되어 있지 않습니다.

```powershell
.\MIC\run.cmd record --label CENTER --distance 1 --seconds 30 --save-raw
```

## Noise profile (무음 기준·소음 보정)

`noise_profile`은 가장 최근의 완료된 NOISE 실험(또는 `--trial 폴더`)에서 필터 후 마이크별 소음 에너지를 읽어 `noise_profile.json`을 만듭니다.

- `noise_power`: 마이크별 소음 에너지(중앙값). 방향 계산 전에 뺍니다. MIC2·MIC4처럼 소음이 큰 마이크 쪽으로 쏠리는 것을 줄입니다.
- `floor`: 소음을 뺀 뒤 남는 값(상위 95%) RMS의 2배(`--multiplier`). 이보다 작으면 UNKNOWN입니다. 기존 녹음에 적용했을 때 0.25~1m 발화 창의 93~100%가 통과하고 소음 창은 0%였습니다. 소음을 빼지 않는 고정 기준은 1m 작은 발화의 절반을 놓쳤습니다.
- 프로필에는 측정 당시의 high-pass·gain이 함께 저장되며, 다른 설정으로 쓰면 오류를 냅니다. NOISE 녹음 중에는 말소리가 없어야 하고, 장소·소음이 바뀌면 다시 만드세요.
- `record --noise-profile`, CPU 서버 `--noise-profile`, `0_RUN --noise-profile`이 같은 파일을 읽습니다. `--floor`/`--noise-power`를 직접 주면 그 값이 우선합니다. 프로필 없이 필터를 켜면 기본 floor는 0.002입니다.

```powershell
.\MIC\run.cmd noise_profile --data MIC\data\15sec_hp   # 또는 --trial MIC\data\15sec_hp\<NOISE 실험ID>
```

## 마이크 조합 비교

같은 실험으로 4마이크 전체(`ALL`), MIC1·3, MIC2·4의 방향 판정 성능을 비교합니다. 비교는 보정된 에너지(`MIC1.csv`~`MIC4.csv`)를 사용하며 마이크와 런타임 임계값은 바꾸지 않습니다.

```powershell
.\MIC\run.cmd compare_mics [--trial-id 실험ID] [--output 폴더]
```

결과는 `mic_comparison/`의 `mic_comparison_report.json`, `direction_comparison.csv`, `mic_pair_threshold_scores.csv`, `mic_level_summary.csv`에 저장됩니다. 조합·임계값 선택에 같은 녹음의 calibration 구간을 쓰므로, 마이크를 확정하기 전에 독립 검증 데이터가 필요합니다.

## 분석

```powershell
.\MIC\run.cmd analyze
```

같은 조건의 특정 실험만 비교하려면 `--trial-id 실험ID`를 반복해서 지정합니다. `--output MIC/data/보고서이름`으로 원본과 별도 폴더에 보고서를 저장할 수 있습니다. 지정한 실험이 누락·중단·구버전 기준이면 오류로 알립니다. 보고서는 기존 3dB 점수와 라벨별 D 분포도 함께 기록합니다.

완료된 실제 하드웨어 실험에서 0~12dB를 0.25dB 간격으로 비교합니다. 좌우 대칭 임계값에 대해 calibration macro-F1이 가장 높은 후보를 고르고, 동률이면 balanced accuracy와 낮은 임계값 순으로 선택합니다. 작은 소리의 발화는 UNKNOWN 오분류로 포함하며, 점수를 높이기 위해 제외하지 않습니다. NOISE 행은 임계값 학습에서 제외하고 음성으로 간주된 비율을 따로 보고합니다. 무음 구간이 많은 발화 실험의 UNKNOWN도 점수에 포함되므로 발화 조건·휴지 구간을 일정하게 유지하세요.

- `MIC/data/threshold_scores.csv`: 후보별 점수
- `MIC/data/threshold_report.json`: 후보 임계값, calibration/validation 혼동행렬과 점수

검증 실험이 없으면 검증 미완료로 표시합니다. 중앙·좌·우 분포가 겹치거나 감도 편향이 크면 임계값만으로 해결되지 않을 수 있습니다. 다른 gain/noise/floor 설정의 실험은 섞어 분석하지 않습니다. 별도 데이터 묶음은 `record --output MIC/data/묶음이름`과 `analyze --data MIC/data/묶음이름`으로 관리하세요.

**중심 보정(offset):** 마이크 감도·착용 상태 때문에 정면(CENTER) 소리의 D가 0이 아닐 수 있습니다(2026-10 측정: 약 −1.1dB, 오른쪽이 더 크게 받음). `analyze`는 기본으로 CENTER calibration 창의 D 중앙값을 offset으로 잡고(`--offset-db auto`), 그 주변에 대칭 임계값(0.05dB 간격)을 고릅니다. `--offset-db 0`이면 예전 대칭 방식입니다. offset을 같은 CENTER 창에서 구하므로 calibration 점수는 낙관적이며, 반복 세트를 번갈아 빼서 확인했을 때 약 0.03 낮았습니다. `compare_mics`는 조합마다 offset을 따로 구합니다.

확정한 값은 실행 옵션으로 넣습니다. 예: `analyze`가 `--direction-offset-db -1.14 --direction-db 0.4`를 출력했다면 CPU 서버·`0_RUN`에 그대로 붙입니다. 측정 중 화면 판정에도 쓰려면 `record --offset-db -1.14 --threshold 0.4`를 씁니다(`d_db`는 보정 없이 저장). 측정 종료 후에는 CPU 서버를 다시 실행하세요. 분석 결과만으로 코드의 기본값을 자동 변경하지 않습니다.

## 자동 테스트

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s MIC/tests -v
```

자동 테스트의 가짜 데이터는 임시 폴더에만 생성하며 `MIC/data`에는 넣지 않습니다.
