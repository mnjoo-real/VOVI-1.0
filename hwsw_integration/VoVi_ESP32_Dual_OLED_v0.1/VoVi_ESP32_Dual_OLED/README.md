# VoVi: ESP32-S3 (4 × INMP441) + Dual SSD1306 OLED

**Version:** prototype 0.1 (2026-10-21)  
**Language:** ESP-IDF C (device) / Python 3.11+ (PC)  
**Design basis:** attached `assets/circuit.html`, `assets/reference_implementation_guide.md`, and VoVi poster.  
**Validation status:** Python unit tests and an end-to-end **synthetic device simulator** have been run. **ESP32 firmware has not been compiled/flashed on a real board, and microphone/I²C hardware has not been validated.**

VoVi divides work between the glasses and a laptop:

```text
INMP441 MIC1+MIC2 ─ I2S0 stereo ┐
                                ├── ESP32-S3 ── TCP/Wi-Fi audio ──> Laptop
INMP441 MIC3+MIC4 ─ I2S1 stereo ┘                     │              │
                                                     │    STT / speech style / SER
                   Dual 128×64 SSD1306 <── TCP/Wi-Fi ┘              │
                   OLED1: transcript + style <───────────── 1-bit bitmap
                   OLED2: emotion icon + left/center/right arrow
```

## 1. Included files

| Path | What it does |
| --- | --- |
| `firmware/main/main.c` | Captures 2 × stereo I²S, reconnects Wi-Fi/TCP, sends 16kHz PCM16, draws 2 SSD1306 framebuffers. |
| `firmware/main/Kconfig.projbuild` | Wi-Fi, IP, shared token, I²C address, microphone conversion parameters. |
| `pc/server.py` | PC TCP server, four-channel packet parsing/sequence checks, RMS direction, inference event routing. |
| `pc/audio_mix.py` | Experimental energy-weighted four-mic mono mix with jitter buffers and slow inter-bus clock correction. |
| `pc/backends.py` | Demo (synthetic captions), optional real faster-whisper STT, custom original VoVi pipeline adapter. |
| `pc/render.py` | Korean text layout, approximate monochrome style weights, 7 fallback vector faces, arrows. |
| `pc/protocol.py` | Binary TCP protocol, SSD1306 page bitmap codec. |
| `pc/preview.py` | Local OLED preview PNGs; no ESP32 required. |
| `pc/simulate_device.py` | Emulates ESP32 audio transmit / OLED receive, for host-only integration tests. |
| `pc/custom_adapter_template.py` | Example interface to connect actual VoVi live/STT/CTC/SER model code. |
| `tests/` | Protocol, Korean frame rendering, and direction tests. |
| `assets/` | User-provided GPIO circuit and implementation guide. |

## 2. Pinout – exactly the supplied wiring

| Device | ESP32 GPIO | Device pins / meaning |
| --- | --- | --- |
| MIC1 and MIC2 | GPIO4 / GPIO5 / GPIO6 | Shared `SCK` / `WS` / `SD` |
| MIC1 / MIC2 | GND / 3.3V | Their individual `L/R` select pins (left/right slots) |
| MIC3 and MIC4 | GPIO12 / GPIO11 / GPIO10 | Shared `SCK` / `WS` / `SD` |
| MIC3 / MIC4 | GND / 3.3V | Their individual `L/R` select pins (left/right slots) |
| OLED1 | GPIO17 / GPIO18 | SDA / SCL; transcript and speech style |
| OLED2 | GPIO19 / GPIO20 | SDA / SCL; emotion and direction |
| All INMP441 / OLEDs | 3.3V / GND | Common regulated 3.3V and common GND |

**Hardware assumptions requiring inspection:** Both OLED modules are **SSD1306 128×64**, I²C address `0x3C` on separate buses. If a display is SH1106, 128×32, SPI, or at address `0x3D`, adapt the display driver/config. The poster identifies SSD1306 but the exact resolutions and module addresses are not provided.

**USB conflict:** ESP32-S3 **GPIO19 = USB D−, GPIO20 = USB D+**. In this build they are OLED2 pins. You cannot simultaneously use them for the native USB D+/D− connection. For uploading, use the board's **separate USB-to-UART port/bridge** (if present), temporarily detach OLED2 from native USB signals, or reassign its SDA/SCL to two board-available GPIOs and update `oled_init_single(1, 19, 20)` + wiring. `ESP32-S3-WROOM-1` is the module name, not a complete dev-board/USB wiring specification. Check the actual carrier board. See [Espressif's USB guide](https://docs.espressif.com/projects/esp-usb/en/latest/esp32s3/usb_device.html).

**Power:** Li-Po → TP4056 protection/charging module → MT3608 5V boost → ESP32 VIN/5V; ESP32 3.3V → peripherals. Measure MT3608 VOUT **before attaching the ESP32**. The given circuit's TP4056 module type/protection and safe operation while charging/discharging need verification. Avoid unverified parallel USB power and boost power.

## 3. Host (Windows/macOS/Linux) – first test without ESP32

From the ZIP's extracted `VoVi_ESP32_Dual_OLED` directory, with Python 3.11 or newer:

```powershell
python -m venv .venv
# Windows PowerShell (activation is not required):
.\.venv\Scripts\python.exe -m pip install -r pc/requirements.txt
# macOS/Linux: source .venv/bin/activate; python -m pip install -r pc/requirements.txt
```

The commands below use the Windows virtualenv executable. On macOS/Linux use `.venv/bin/python` instead. From the outer `hwsw_integration` folder, you can also run `./vovi.cmd setup` then `./vovi.cmd preview` on Windows; this uses the outer `.venv` and selects the source directory automatically.

Install a Korean TrueType/OpenType font locally if your OS lacks one. Most Windows systems have `C:\Windows\Fonts\malgun.ttf`; macOS usually provides Apple SD Gothic Neo. On Linux install a Korean font through your system package manager. You may override `VOVI_FONT` and `VOVI_FONT_BOLD` to point to local font files; **no font files are included in this ZIP**.

Generate two preview images:

```bash
.\.venv\Scripts\python.exe -m pc.preview
```

Images will be under `preview/oled1_caption.png` and `preview/oled2_emotion.png`.

Run the host in **synthetic caption demonstration mode** (terminal A):

```powershell
$env:VOVI_TOKEN="replace_with_10_or_more_random_ascii"
.\.venv\Scripts\python.exe -m pc.server --backend demo --host 127.0.0.1 --port 8765 --token $env:VOVI_TOKEN
```

In a second terminal, simulate the device (same token):

```powershell
$env:VOVI_TOKEN="replace_with_10_or_more_random_ascii"
.\.venv\Scripts\python.exe -m pc.simulate_device --token $env:VOVI_TOKEN --seconds 4.5
```

This generates `preview/simulated_oled1.png` and `preview/simulated_oled2.png`. **This demonstration does not transcribe audio**: the emulator sends 4-channel synthesized sine waves; `DemoBackend` sends fixed sample Korean captions.

### Automated unit tests

```bash
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest -q
```

### Actual voice-to-text mode (needs additional models and CPU/GPU time)

```bash
.\.venv\Scripts\python.exe -m pip install faster-whisper
.\.venv\Scripts\python.exe -m pc.server --backend whisper --host 0.0.0.0 --port 8765 \
  --token YOUR_SAME_TOKEN --model large-v3-turbo --device auto --compute-type default
```

On **Windows PowerShell**, put this on one line (the above `\` is Unix line continuation):

```powershell
.\.venv\Scripts\python.exe -m pc.server --backend whisper --host 0.0.0.0 --port 8765 --token $env:VOVI_TOKEN --model large-v3-turbo --device auto --compute-type default
```

The model downloads on first run if not already cached and is loaded **once before the PC begins accepting ESP32 sessions**. The host uses a simple amplitude endpoint detector (default ~0.6 seconds of silence) and periodic tentative captions. This mode is real Whisper STT, but uses only a rough **word-energy/bold heuristic**, **not** the original Ahn syllable-alignment speech-style implementation. SER is **neutral** until you connect a real SER pipeline.

### Experimental four-microphone weighted STT input

Add `--stt-input weighted` to the server command to combine MIC1..4 into one
mono stream for the existing single backend. No firmware change is needed.
The default `--stt-input mic1` preserves the original input for comparison.
From the outer `hwsw_integration` folder on Windows:

```powershell
$env:VOVI_TOKEN="vovi_local_development_42"
.\vovi.cmd server --host 0.0.0.0 --backend whisper --model small --device cpu --compute-type int8 --port 8765 --token $env:VOVI_TOKEN --stt-input weighted
```

Weights follow smoothed channel energy after optional `--mic-gain` and
`--noise-power` calibration, with crossfades between weights. Logs report MIC1..4
weights every five seconds. Loud noise can dominate; this is not a trained
speech separator or beamformer. Direction estimation still uses all raw channels.

The mixer pairs audio relative to the first received sample of each bus, keeps
about 64 ms of reserve, and smoothly resamples bus 1 to follow bus 0 using FIFO
occupancy feedback (maximum rate correction 0.5%). It does not measure initial
capture offsets or align acoustic delays/phases. Clock correction and buffering
are approximate; compare recognition accuracy and latency against MIC1 and run
a long hardware test. A stalled bus or excessive buffering disconnects the
session instead of silently dropping samples. Each connection starts a new mixer.
Synthetic unit and server-routing tests do not establish real microphone quality.

Run the mixer tests without installing pytest:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_audio_mix.py -v
```

### Connect the full original VoVi live + SER code

The uploaded README points to another repository's `backend/live.py`, `config/live.yaml`, and model checkpoints. **Those source files/checkpoints are not present in the provided attachments.** Therefore the actual 7-emotion wav2vec2 model, survey-derived 8-Twemoji mapping, original syllable timestamps/pitch→color, and canonical transcript pipeline **cannot be reconstructed faithfully here**.

Implement `pc/custom_adapter_template.py` as a new file `pc/my_adapter.py` with a `create()` factory returning an object exposing:

```python
feed(samples: numpy.ndarray, sequence: int, final: bool = False) -> list[dict]
```

The input is **16kHz float32 mono PCM** (MIC1). Return e.g.:

```python
[{
    "text": "오늘 발표는 정말 중요합니다!",   # canonical STT transcript
    "final": True,                       # False = mutable partial
    "emotion": "happiness",              # from YOUR trained SER
    "style_tokens": [
        {"text": "오늘 발표는 ", "weight": 400},
        {"text": "정말 중요합니다", "weight": 700, "emphasis": True},
    ],
}]
```

Then:

```powershell
.\.venv\Scripts\python.exe -m pc.server --backend adapter --adapter pc.my_adapter:create --host 0.0.0.0 --token $env:VOVI_TOKEN
```

The actual `LiveSession.feed(samples, sequence, final=False)` signature comes from the attached guide, but **its return shape and constructor are unknown**. Adapt the exact return schema rather than assuming it matches this example. Your model-specific code must map probabilities to the actual survey-derived emotion emoji classes if you want the original VoVi mapping. Currently OLED2 uses standalone **monochrome vector emotion faces** as provisional category indicators, not the 8 selected Twemoji bitmaps.

## 4. Flashing ESP32-S3 firmware

Requirements: **ESP-IDF v5.4.x**, Python dependencies for ESP-IDF and an ESP32-S3 development board/carrier with an accessible flashing port. Instructions (in an ESP-IDF terminal):

```bash
cd firmware
idf.py set-target esp32s3
idf.py menuconfig
```

In **VoVi device settings**, configure:

- `Wi-Fi SSID` / `Wi-Fi password`
- `PC local IPv4 address`: from Windows `ipconfig`, look for WLAN IPv4 (e.g. `192.168.1.10`)
- `PC TCP port`: `8765` (must match the server)
- `Shared LAN token`: identical to `VOVI_TOKEN` on the PC; 1–32 ASCII characters, not the default placeholder
- `SSD1306 I2C address`: `0x3C` initially, verify the module (separate buses allow the same address)
- `INMP441 raw signed32 to PCM16 bit shift`: start at `16`, **verify physically**; no universal shift guaranteed
- `PCM integer gain`: start at `1`; change only after evaluating raw levels and clipping

Build and upload:

```bash
idf.py build
idf.py -p COM5 flash monitor   # Windows: REPLACE COM5 with your board's actual serial port
# On macOS/Linux, replace COM5 with the actual /dev/ttyUSB* or /dev/cu.* port.
```

**The ESP32 native USB connection may not work while OLED2 is wired to GPIO19/20.** See section 2 before flashing. Use a USB-to-UART bridge or temporarily isolate OLED2 if needed.

Start the PC server on the laptop's LAN interface **before resetting the ESP32**:

```powershell
$env:VOVI_TOKEN="YOUR_IDENTICAL_TOKEN"
.\.venv\Scripts\python.exe -m pc.server --backend demo --host 0.0.0.0 --port 8765 --token $env:VOVI_TOKEN
```

Allow local inbound TCP 8765 through the host firewall, and connect both devices to the **same trusted Wi-Fi LAN**. Do **not** expose port 8765 to the public internet. This prototype uses a plaintext token over TCP (no TLS), so it is NOT suited to untrusted networks.

Boot behavior: OLED1 shows a vertical-bar test pattern, OLED2 a check pattern. After Wi-Fi and host authorization, the host replaces them with VoVi bitmaps. The example caption mode shows a sentence approximately every 4s of captured MIC1 audio; only `--backend whisper` or `--backend adapter` uses spoken content.

## 5. Protocol (v1)

Transport is **TCP**, not WebSocket. This was chosen for a dependency-minimal firmware and is a documented deviation from the WebSocket *recommendation* in the attached implementation guide. The endpoint is still **LAN-only**; it reuses the existing VoVi analysis through the adapter interface instead of modifying the existing browser server.

1. Device connects to `PC_IP:8765`, sends `b'VOV1' + token_ascii_padded_to_32_bytes`.
2. PC replies `b'OKAY'` or `b'NOPE'`.
3. Device sends 2 I²S packet streams, each header `struct.pack('<4sBBHIQ', b'VOV1', 0, group, samples, seq, first_index)` (20 bytes), followed by 16-bit little-endian interleaved stereo PCM (4 bytes per stereo sample).
4. PC sends OLED frames, each header `struct.pack('<4sBBIH', b'VOV1', 1, oled_id, revision, 1024)` (12 bytes), followed by **1024 bytes** in SSD1306 page order.
5. PC enforces sample sequence/index continuity per I²S bus. If data are lost or queues overflow, the prototype stops that session instead of silently splicing missing audio.

At 16kHz, 4 channels of PCM16 are ~128,000 bytes/sec, excluding TCP/IP and headers; ~125 packets/sec total at 256 samples per I²S stereo group (62.5 packets/sec/group). Four microphones do **not** imply four speakers. STT uses MIC1 by default, or a four-mic mono mix with `--stt-input weighted`, to produce a single transcript. All four are used for coarse left/right energy comparison.

## 6. Direction and visual style

All physical directions are from the glasses wearer's perspective: MIC1/2 are RIGHT and MIC3/4 are LEFT. Electrical I2S L/R slot selection is unchanged. Previously recorded CSV labels and dB signs use an older convention and must not be silently reused.

For each microphone channel i, measure averaged mean-square PCM energy P_i in short frames:

```
PL = (P3 + P4)/2  # wearer LEFT
PR = (P1 + P2)/2  # wearer RIGHT
D_dB = 10 log10((PL + epsilon)/(PR + epsilon))
if D_dB > tau:  LEFT
if D_dB < -tau: RIGHT
otherwise:     CENTER
```

The CLI default `--direction-db 3.0` is a **provisional example threshold**, **NOT a copied measurement from the poster**, which did not specify the numeric tau. Test & calibrate using microphone sensitivity correction (`--mic-gain` for each channel and `--noise-power` for the noise floor). `--direction-floor` suppresses arrows when the audio is too quiet. The second I²S peripheral has an independent clock; group signals are not sample-locked, so this is only **coarse energy comparison**, not accurate direction-of-arrival or front/back localization.

| Requested OLED output | Current available implementation |
| --- | --- |
| OLED1 Korean STT | `WhisperBackend` (actual model optional) or custom live adapter; demo uses canned text |
| OLED1 loudness→weight | True 400/700 weight using PC font files if available; whisper mode uses **uncalibrated word RMS** only |
| OLED1 emphasis/pause/extension | Adapter can send `emphasis`, `pause`, `extension` booleans; rendered as `!`, `…`, `~` |
| OLED1 pitch→color | **Not possible** on monochrome SSD1306; no false claim of color support |
| OLED2 emotion | Seven provisional monochrome vector faces; neutral fallback without trained SER |
| OLED2 direction | Energy ratio based on 4 channels; left, center, right, unknown |
| Full 8 surveyed emoji / Ahn word timing | Needs original trained models, VA map, live pipeline and additional integration |

The two OLED outputs represent different information from a **single** recognized utterance. UI updates are asynchronous with the mic sampling loops; stale OLED frames are coalesced on PC. There is no claim of lip-synchronized rendering or measured wearable end-to-end latency.

## 7. Systematic physical validation checklist

1. Identify exact ESP32-S3 board model, flash/PSRAM and USB-UART wiring; resolve GPIO19/20 vs native USB first.
2. Check MT3608 VOUT with a multimeter at **~5V** before powering the board. Verify grounds and regulator loading.
3. Power OLEDs and look for **different startup patterns**. If blank: inspect I²C addresses, SSD1306 vs SH1106, pull-ups and GPIO routing.
4. Power microphones. With a scope or logic analyzer check BCLK = ~1.024 MHz (`16000×64`), WS = 16kHz, and verify left/right slot mapping for each pair.
5. Record raw signed32 sample ranges and PCM16 via the PC; verify polarity, scale, clipping and 16kHz actual rate. Adjust `PCM_SHIFT` and `PCM_GAIN` only from observed data.
6. Run `--backend demo` on PC; verify *physical* OLED1/OLED2 receive updates. The emulator is not sufficient for this criterion.
7. Run `--backend whisper`; speak Korean into MIC1, confirm real transcript and note partial/final latency and memory growth.
8. Reconnect Wi-Fi/reboot PC mid-stream; confirm a fresh authenticated session without audio timestamps silently concatenating across missing data.
9. Calibrate left/center/right thresholds in multiple positions, distances and noise environments. Verify at least 5–10 min stable audio without I²S overruns.
10. Hook up the original CTC/syllable alignment, speech style, trained 7-emotion classifier, and final 8-emoji VA mapping; measure end-to-end capture→display latency separately from GPU-only backend RTF.

## 8. What has and has not been verified here

**Verified on host:** Python module syntax, unit tests, Korean bitmap production, protocol header consistency, device-simulator exchange of audio and both OLED framebuffers.

**Not verified:** ESP-IDF C build in the intended toolchain (not installed here), 4 physical INMP441 channel polarity/shift, hardware I²C behavior, actual onboard USB/UART constraints, PCM quality, model STT accuracy, emotion model, screen readability through the real optical combiner, end-to-end timing, noise robustness.

The VoVi poster reports GPU backend RTF 0.0329 and SER Macro F1 0.6414, but **those numbers are from the submitted research experiment, not new measurements from this implementation**.

External technical references: [ESP-IDF I²S standard mode](https://docs.espressif.com/projects/esp-idf/en/v5.4.2/esp32s3/api-reference/peripherals/i2s.html) · [ESP32-S3 native USB GPIOs](https://docs.espressif.com/projects/esp-usb/en/latest/esp32s3/usb_device.html) · [INMP441 datasheet](https://invensense.tdk.com/wp-content/uploads/2015/02/INMP441.pdf).
