# GPU full-backend latency benchmark

## Purpose

Measure whether the GPU-backed live processing path can keep up with recorded
Korean speech while running the complete inference stack: faster-whisper STT,
Korean CTC syllable alignment, Ahn acoustic mapping, and the selected SER
provider. The benchmark is a reproducible backend performance measurement, not
a claim about physical end-to-end latency in the glasses prototype.

## Clock and latency definitions

The benchmark feeds 16 kHz PCM in 0.5-second chunks. Each chunk is assigned its
original source-audio arrival time. One `LiveSession` backend processes requests
serially; a measured request duration therefore contributes queue wait to later
chunks.

| Output field | Definition | Includes |
| --- | --- | --- |
| `model_load_seconds` | Construct and load all selected GPU models | cold start only |
| `warmup_seconds` | Discarded first `LiveSession` pass | model/JIT/cache warmup |
| `realtime_factor` | total backend processing seconds divided by source seconds | all backend work |
| `partial_response_latency_seconds` | response finish minus partial event source end | queue wait and partial ASR |
| `final_response_after_endpoint_seconds` | response finish minus final event source end | queue wait and final backend work after endpoint detection |
| `final_response_after_last_word_seconds` | response finish minus final caption's last word end | endpoint silence, queue wait, ASR, alignment, acoustic mapping, SER |
| `stage_ms` | per-final-event ASR, alignment, acoustic mapping, SER/head timing | model stages only |
| `simulated_queue_seconds` | source-audio backlog at each response | sustained-throughput risk |
| `final_drain_seconds` | time remaining after source audio ends | backlog at end of recording |

`median`, `p95`, and `max` are emitted for latency distributions. A recording
passes the limited backend throughput check only when RTF is under 1 and the
simulated queue stays below 12 seconds. That check does not establish user-facing
real-time use.

## Explicitly out of scope

This script does not measure microphone ADC capture, browser AudioWorklet and
iframe transport, Wi-Fi, ESP32 packet handling, OLED scanout, or browser paint.
Consequently it must be described as **GPU full-backend latency on recorded PCM
with virtual real-time arrivals**, not as physical microphone-to-display latency.

## Colab GPU run

Generate the self-contained notebook from the repository root:

```powershell
.venv/Scripts/python.exe scripts/build_t4_notebook.py --full-audio --output notebooks/gpu_full_latency_t4.ipynb
```

Open `notebooks/gpu_full_latency_t4.ipynb` through the Colab extension, choose a
GPU runtime, and execute its cells in order. The notebook refuses a CPU-only
runtime and writes `gpu_pipeline_report.json` to:

```text
MyDrive/0_VOVI/fine tuning/provisional-full-pipeline-2026-10-15/full-audio/
```

The report records the observed GPU name and verifies that STT, CTC alignment,
and SER are all on CUDA. Preserve the emitted JSON before comparing runs.
