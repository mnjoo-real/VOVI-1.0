# ESP32-S3 port: initial implementation

Read both adjacent `hardware/README.md` and
`hardware/ESP32S3_4MIC_2OLED_circuit.html`. Pin assignments stay unchanged.
Fine-tuning is deferred. Models remain on PC/GPU; ESP32 handles capture,
transport and OLED display. Existing browser access restrictions stay intact.

Current UI screenshots are `data/validation/current_live_ui.png` (idle controls)
and `current_emotion_replay_ui.png` (actual-model prerecorded emoji example).
The latter is not a live microphone or accuracy result.

Current browser server uses CPU STT and alignment configuration. Emotion uses
CUDA only if available in the process running the model. The local torch check
reported CUDA unavailable. Colab's saved G4 recorded benchmark is a separate
runtime; no browser/ESP32-to-Colab audio bridge has been implemented. VA regression
and audEERING are also not the active live emotion provider yet.

## Implemented foundation

`backend/device_transport.py` decodes versioned PCM packets, checks exact session,
sequence and collected sample indices, normalizes PCM16 with sign preserved,
assembles existing LiveSession analysis chunks, and flushes the final remainder.
Packet loss/reorder closes the bridge rather than changing the audio clock.
This is an in-process adapter, not a LAN/WebSocket listener or board firmware.
It must run in a serialized inference worker, separate from network reception.

Protocol v1: mono 16kHz PCM16 little endian only, up to 1600 samples per packet.
Header is exactly 32 bytes, little-endian `<4sBBHIIQII`:

| Byte offset | Field |
| --- | --- |
| 0 | Magic `VOVI` (4 bytes) |
| 4 | Version 1 (uint8) |
| 5 | Reserved flags 0 (uint8) |
| 6 | Header size 32 (uint16) |
| 8 | Session identifier (uint32; not authentication) |
| 12 | Packet sequence starting at 0 (uint32) |
| 16 | First collected sample index starting at 0 (uint64) |
| 24 | Sample rate 16000 (uint32) |
| 28 | Samples in this packet (uint32) |
| 32 | PCM16 payload (2 × sample count bytes) |

The initial mono contract intentionally does not imply synchronization of two
I2S controllers or four microphones. Source bit alignment must be measured on
the board before conversion. No firmware shift/gain constant is assumed.

## Next dependencies

Need the ESP32-S3 board model, OLED controller/resolution/color/address and
USB-UART versus native USB upload path. Existing OLED2 GPIO19/20 overlaps native
USB according to the circuit guide. OLED specifications remain unknown; no
SSD1306/128×64 claim or framebuffer layout is selected yet.

After confirming these, add authenticated bounded device transport and firmware
capture, then PC-rendered Korean bitmaps and OLED scheduling. Mono OLED cannot
reproduce Ahn pitch colors or colored Twemoji assets: document any adaptation.
Actual board capture, LAN performance and OLED rendering are unverified.
