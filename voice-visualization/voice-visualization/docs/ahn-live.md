# Ahn caption system: live implementation

Primary reference: [uploaded full paper](../papers/Visualizing%20speech%20styles%20in%20captions%20for%20deaf%20and%20hard-of-hearing%20viewers.pdf), Ahn et al., *International Journal of Human–Computer Studies* 194 (2025), 103386, DOI 10.1016/j.ijhcs.2024.103386.
The PDF is local and ignored by git. Implementations should consult the actual
paper, especially sections 3.1–3.2, 4.1 and 6.4.

## Paper rules and live adaptations

| Paper section | Rule | Implementation |
| --- | --- | --- |
| 3.1 | Korean syllable timing; RMS, pitch, duration per syllable | Existing cached Korean CTC provider; RMS on accepted intervals; one utterance pitch track reused for all intervals |
| 3.2 | Long syllable above silence threshold gets `~` directly after that syllable | `OnlineStyles`; provisional duration quantile and configurable silence floor |
| 3.2 | Pitch **and** volume above thresholds imply emphasis | Same conjunction; one `!` at the word end, even when multiple syllables qualify |
| 3.2 | Long inter-word space gets `…` before that space | Global session-clock gap, including between utterances; marker rendered before separator |
| 3.2 | Paint-on reveals **words**, not individual syllables, at word start | Delayed playback of finalized word timings; each revealed word has per-syllable visuals |
| 3.2 | Pitch min/median/max maps green/white/red | Existing pure mapping: `#83BF9A`, `#FFFFFF`, `#D35634` |
| 3.2 | Volume range divided into four boldness levels | Existing mapping: 300/500/700/900 |
| 4.1 | Noto Sans KR, 18px, `#000000BF`, bottom center, at most two lines | Shared caption CSS; live caption pages of about 50 characters |
| 6.4 | Evaluation used recorded lectures; real-time applicability needs further validation | Live mode is an engineering adaptation, not a validated reproduction |

The paper uses corrected ready-made text and statistics from the entire video.
Live mode instead consumes uncorrected streaming ASR and keeps bounded session
statistics (current finalized utterance plus previous finalized observations,
never future audio). Warmup suppresses detection markers until 20 measured units;
colors/weights can appear earlier. Threshold quantiles and the YIN periodicity
cutoff are engineering defaults, **not paper-reported constants**. Already
finalized visuals are not recolored when statistics change. Mixed speakers are
not separated, so session statistics assume one principal speaker.

## Implemented sequence

1. Browser microphone → AudioWorklet mono PCM → stateful 16kHz resampling →
   sequential local HTTP chunks → persistent faster-whisper → revisable partials
   and finalized utterances → Only STT/Ahn rendering.
2. Finalized utterances → cached Korean CTC alignment → accepted syllable
   acoustics/style/visuals. A word with missing, overlapping, out-of-word or
   rejected syllable timing falls back as a whole to word features. No proportional
   syllable times are invented. Non-Hangul text and ASR punctuation are preserved.
   Fallback duration detection uses the explicitly labeled word-duration proxy.
3. Added stage timings, RTF benchmark, JSON session export, bounded buffering,
   cached models, smaller live beam, selectable live pitch backend, backend warmup
   before capture, preallocated audio storage and browser integration checks.
   Sustained real-time throughput and perceptual quality require separate evidence.

Milestone 6.5 human review remains **deferred / quality not accepted**. Its
datasets, annotations, review UI and production recovery thresholds are retained.
The live payload has schema `live-v1`; it does not insert new fields into offline
Timeline v0.1 or activate syllable rendering in the existing replay renderer.

## Run locally

### Colab GPU microphone prototype (2026-10-15)

Open `notebooks/live_microphone_embedding_ser_gpu.ipynb` in browser Colab,
select T4, and execute the first four code cells individually. Do not Run All:
the last code cell shuts down the server. Use the microphone controls in the
fourth cell's iframe; allow browser microphone access. Microphone PCM is sent
to Colab, processed with CUDA STT/CTC and the trained frozen-encoder SER head,
and returned using the existing live-v1 renderer. There is no new training.
The Colab launcher preloads and checks all GPU model devices before serving.
It preserves the bounded queues, single-session token, and exact-origin checks;
only the exact configured HTTPS `*.prod.colab.dev` origin is additionally allowed.
The server binds to loopback and uses Colab's kernel-port iframe proxy.
Official API reference: https://github.com/googlecolab/colabtools/blob/main/google/colab/output/_util.py
The window-based helper is deprecated; the iframe API delegates microphone permission.
Actual Colab microphone permission, network throughput and end-to-end latency
remain unverified until executed there. Finalized captions have utterance and
processing delay. Optional export stores text/features/metrics, not microphone
audio. Stop capture before stopping the server, then disconnect the GPU runtime.
Human emoji suitability evaluation remains deferred as future work.

From the repository directory, with the existing environment and cached models
(the current live configuration selects the explicitly prepared local `base` ASR):

```powershell
.\.venv\Scripts\python.exe scripts/serve_live.py --port 8000
```

Open **http://127.0.0.1:8000/frontend/live.html** and press **마이크 시작**.
The browser needs microphone permission. Capture begins after cached models and
the acoustic backend are ready. This server also serves the existing replay pages.
Stop flushes the worklet tail, queued chunks and the remaining utterance. Recording
does not persist microphone audio; alignment uses an automatically deleted
temporary FLOAT WAV. Optional export saves only recognized text, feature
values, timestamps and diagnostic metrics. Logs/history retain the latest 500
events. The browser's normal permission prompt is required.

`config/live.yaml` controls chunk size, partial interval, silence floor/endpoint,
maximum utterance duration, statistics capacity, warmup, thresholds, alignment,
live ASR beam/threads, `pitch_backend` (`yin` or `pyin`), and optional `stt_model`.
Null `stt_model` inherits `config/stt.yaml`; a repository-relative model directory
selects an explicitly downloaded model. The live server never downloads models.
Missing ASR models cause a visible startup error; missing CTC models cause an
explicit word fallback. Dependencies are the existing `requirements.txt` and
`requirements-alignment.txt`.

For a smaller multilingual ASR model, explicitly prepare one:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_live_model.py --model base
```

The current configuration already sets `stt_model: data/models/faster-whisper-base`.
Smaller models trade recognition quality for speed; existing offline settings do
not change. Models under `data/models/` are ignored by git.

The transport permits one local session, checks sequence numbers and same-origin
requests, validates bounded finite PCM, serializes inference, and expires abandoned
sessions after 120 seconds. A 12-second browser PCM queue and 20-event presentation
queue prevent unbounded lag. Overflow stops capture with an error instead of
silently dropping speech. Endpointing uses a provisional RMS floor and 0.6 seconds
of silence, with an 8-second hard cap. Noise can defeat RMS endpointing; hard caps
can split words and need later tuning. Very slow model inference can also exceed
the 120-second request timeout.

Final Ahn captions replay the source word intervals **after processing**, while
partial plain text appears separately. This preserves relative speech pace but
adds utterance/inference/presentation delay; it is not synchronization with the
speaker's current mouth movement. Condition switching keeps the same display
clock. Pages are grouped for legibility without changing canonical exported text.

## Evidence and repeatable checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
node --test tests/*.cjs
.\.venv\Scripts\python.exe scripts/check_foundation_browser.py --live
.\.venv\Scripts\python.exe scripts/benchmark_live.py --seconds 8
```

`--live` uses a synthetic microphone, ASR and pitch to check the actual worklet,
resampling, HTTP transport, final flush, condition switching and restart. It writes
`data/validation/live_browser_report.json`; this is not researcher listening
evidence. `benchmark_live.py` uses real recorded PCM and cached real models,
reporting model load, partial/final cost, acoustic/ASR/alignment timings, RTF and
word fallback coverage. RTF > 1 means processing takes longer than source audio;
an 8-second replay alone cannot establish sustained latency or scientific accuracy.
Use `--skip-partials`, `--model` and `--pitch-backend` for explicit comparisons.
Record CPU contention and cold/warm backend state when interpreting comparisons.

Current recorded-PCM results on this CPU: `small` with pYIN took 47.33 seconds
for 8 seconds of source audio (RTF 5.92); prepared `base` with warmed YIN took
18.62 seconds (RTF 2.33), including two partial revisions and final processing.
These runs change multiple settings and backend startup state, so they demonstrate
the combined configuration change rather than an isolated speedup or accuracy
improvement. Both are slower than sustained real time. The base run used actual
cached CTC alignment and displayed 5 of 19 words with complete accepted syllable
coverage; remaining words used the documented fallback. Coverage is not accuracy.
See `data/validation/live_benchmark_base.json` for transcripts and stage timings.
Low-latency continuous use on this CPU remains an optimization task; GPU settings,
smaller models, reduced partial frequency and optional word-only mode can be
benchmarked explicitly without representing them as paper-faithful syllable output.
