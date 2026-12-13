# VoVi 1.0: Speech-Style, Emotion, and Direction Captions on a Dual-OLED Wearable Prototype

VoVi 1.0 is a research prototype that presents spoken Korean to Deaf and hard-of-hearing (DHH) users as captions that carry more than the literal transcript. A head-worn ESP32-S3 board with four MEMS microphones and two 128x64 OLED displays streams audio features to a PC, which runs speech recognition, rule-based speech-style visualization, speech emotion recognition (SER), and left/right sound-direction estimation, and returns rendered bitmaps to the displays.

This repository is the first version of the project. The follow-up system (two-way speech/sign translation glasses) is maintained separately as VOVI-2.0.

> Status summary. The CPU pipeline (ESP32 capture, PC inference, OLED output) has been run on the physical board. The SER model, calibration, and abstention policy were evaluated offline on an internal holdout of a Korean emotional speech corpus. Direction thresholds were fitted on calibration recordings only. No study with DHH participants, no human listening validation of the caption styles, and no independent validation of the direction estimator have been completed. GPU (Google Colab) inference exists only as experimental notebooks and an experimental client path; the planned GPU integration of the full device pipeline is not implemented.

## Contents

1. [Research Motivation](#1-research-motivation)
2. [Technical Contributions](#2-technical-contributions)
3. [System Architecture](#3-system-architecture)
4. [Real-Time Speech Visualization](#4-real-time-speech-visualization)
5. [Speech-to-Text](#5-speech-to-text)
6. [Speech Emotion Recognition](#6-speech-emotion-recognition)
7. [wav2vec2 Embedding and MLP Classifier](#7-wav2vec2-embedding-and-mlp-classifier)
8. [Probability Calibration and Abstention](#8-probability-calibration-and-abstention)
9. [Microphone Array and Sound Direction Estimation](#9-microphone-array-and-sound-direction-estimation)
10. [ESP32 and Dual OLED Integration](#10-esp32-and-dual-oled-integration)
11. [Experimental Methodology and Results](#11-experimental-methodology-and-results)
12. [Repository Structure](#12-repository-structure)
13. [Installation and Reproducibility](#13-installation-and-reproducibility)
14. [Limitations and Development Status](#14-limitations-and-development-status)

---

## 1. Research Motivation

Conventional speech-to-text captions transmit the words of an utterance but discard paralinguistic information such as emphasis, pauses, elongation, speaking rate, pitch, loudness, and affect. Ahn et al. proposed a caption system that encodes several of these speech styles typographically (Ahn et al., *Visualizing speech styles in captions for deaf and hard-of-hearing viewers*, International Journal of Human-Computer Studies 194, 103386, 2025, DOI 10.1016/j.ijhcs.2024.103386). Their evaluation used corrected transcripts and statistics computed over entire recorded lectures.

VoVi 1.0 asks whether that representation can be produced causally from live, uncorrected speech recognition on a small wearable display, and extended with two additional cues that captions normally omit:

- the estimated emotion of an utterance, presented as a single emoji that is shown only when the classifier is sufficiently confident; and
- the coarse direction of the active sound source relative to the wearer (left, center, right).

The work is engineering research: it builds and measures the pipeline, and it explicitly leaves perceptual and usability claims to future studies.

## 2. Technical Contributions

1. **Causal reimplementation of the Ahn et al. speech-style captions.** Extension (`~`), emphasis (`!`), pause (`…`), word-timed paint-on presentation, pitch-to-color and loudness-to-weight mappings, computed from bounded session statistics rather than whole-recording statistics, with Korean syllable timing from CTC forced alignment and an explicit word-level fallback when alignment fails.
2. **A frozen-encoder SER model trained on annotator vote distributions.** A 1024-dimensional mean-pooled wav2vec2 embedding feeds a small MLP trained with soft-label cross-entropy on seven emotion categories, compared across six training-data subsets and three input representations (18 configurations).
3. **Post-hoc temperature calibration and a confidence/margin abstention policy.** Calibration and policy parameters were fixed on development data before test evaluation; the trade-off between display coverage and accuracy is reported rather than a single accuracy figure.
4. **Energy-based left/right direction estimation on a four-microphone wearable.** A streaming high-pass filter, per-location noise profiling, a center-offset correction, and a symmetric dB threshold fitted on recorded calibration trials, with comparison of microphone subsets.
5. **A complete device loop on low-cost hardware.** An ESP-IDF firmware for an ESP32-S3 with two I2S microphone buses and two I2C OLEDs, a versioned binary TCP protocol, an energy-only streaming mode that reduces Wi-Fi traffic, and PC-side rendering of Korean text, style markers, emoji, and direction arrows into 1-bit framebuffers.

## 3. System Architecture

```mermaid
flowchart LR
    subgraph Wearable["ESP32-S3 wearable"]
        M["4 x INMP441<br/>2 I2S buses, 16 kHz"]
        O1["OLED1 128x64"]
        O2["OLED2 128x64"]
    end
    subgraph PC["PC (CPU inference)"]
        RX["TCP server<br/>protocol VOV1"]
        DIR["Direction estimator<br/>HPF + energy ratio"]
        STT["ASR<br/>faster-whisper / SenseVoice / Zipformer"]
        AHN["Ahn style engine<br/>pitch, RMS, duration, gaps"]
        SER["SER<br/>wav2vec2 embedding + MLP<br/>+ calibration / abstention"]
        R["1-bit renderer<br/>Korean text, markers, emoji, arrows"]
    end
    LM["Laptop microphone"]
    M -- "PCM or per-group energy" --> RX
    RX --> DIR
    LM --> STT
    RX -. "optional weighted 4-mic mix" .-> STT
    STT --> AHN
    STT --> SER
    DIR --> R
    AHN --> R
    SER --> R
    R -- "1024-byte bitmaps" --> O1
    R -- "1024-byte bitmaps" --> O2
```

All model inference runs on the PC. The ESP32 handles acquisition, transport, and display only. In the main CPU configuration the laptop microphone supplies the speech signal for recognition, while the four wearable microphones are used for direction estimation; a mode that mixes the four wearable channels into one recognition stream is implemented but has not been compared against the laptop microphone on hardware ([hwsw_integration/CPU/README.md](hwsw_integration/CPU/README.md)).

Two code bases contribute to this pipeline:

| Component | Location | Role |
| --- | --- | --- |
| Caption research prototype | [voice-visualization/voice-visualization/](voice-visualization/voice-visualization/README.md) | Offline timeline replay, browser live captions, Ahn mapping, CTC alignment, SER training and evaluation |
| Portable SER bundle | [D0_embedding/](D0_embedding/README_KO.md) | Self-contained inference package for the selected SER model |
| Hardware/software integration | [hwsw_integration/](hwsw_integration/GETTING_STARTED_KO.md) | ESP32 firmware, PC server, STT engines, OLED rendering, direction measurements |
| Circuit and early design notes | [hardware/](hardware/README.md) | Wiring of the ESP32-S3, four INMP441 microphones, two OLEDs, and power path |

## 4. Real-Time Speech Visualization

The caption research prototype compares two conditions that share one canonical transcript, so that only the visualization differs: **Only STT** (plain white text) and **Ahn** (speech-style captions). Detection logic and visual mapping are separate modules ([backend/ahn_mapping.py](voice-visualization/voice-visualization/backend/ahn_mapping.py), [backend/live.py](voice-visualization/voice-visualization/backend/live.py); a standalone copy for the device path is in [hwsw_integration/Ahn/](hwsw_integration/Ahn/README.md)).

**Mappings.** For a unit with pitch $f$ and the session's minimum, median, and maximum pitch $f_{\min}, f_{\mathrm{med}}, f_{\max}$, the color is linearly interpolated in RGB between `#83BF9A` (at $f_{\min}$), `#FFFFFF` (at $f_{\mathrm{med}}$), and `#D35634` (at $f_{\max}$). Loudness (RMS) is normalized to $[0, 1]$ over the session range and divided into four equal-width bins mapped to font weights 300, 500, 700, and 900.

**Detection rules (live configuration).** With $Q_p(\cdot)$ the $p$-quantile of the bounded session history (at most 2,000 units, current utterance included, no future audio):

| Marker | Condition | Display |
| --- | --- | --- |
| Extension | duration $> Q_{0.95}$(duration) and RMS $>$ silence floor (0.008) | `~` after the syllable |
| Emphasis | pitch $> Q_{0.90}$(pitch) and RMS $> Q_{0.90}$(RMS) | one `!` at the end of the word |
| Pause | inter-word gap $> Q_{0.90}$(gap), measured on the session clock | `…` before the gap |
| Paint-on | finalized word start times | words revealed at their original relative timing |

Markers are suppressed during a warm-up of 20 measured units, and already displayed captions are never recolored. The quantiles, warm-up, and silence floor are engineering defaults documented in [config/live.yaml](voice-visualization/voice-visualization/config/live.yaml); they are not constants reported by Ahn et al. A per-section mapping between the paper and the live adaptation is given in [docs/ahn-live.md](voice-visualization/voice-visualization/docs/ahn-live.md).

**Syllable timing.** Finalized utterances are force-aligned to Korean syllables with a CTC model (`kresnik/wav2vec2-large-xlsr-korean`, [config/alignment.yaml](voice-visualization/voice-visualization/config/alignment.yaml)). If any syllable of a word is missing, overlapping, outside the word interval, or rejected, the whole word falls back to word-level features; proportional syllable times are never synthesized.

**Display constraints on the OLED.** The 1-bit displays cannot render the pitch colors, and weight is approximated by a bold/regular distinction; the device path shows the `~`, `!`, and `…` markers. Word times on the device path come from Whisper word timestamps, not syllable alignment ([hwsw_integration/0_RUN/README.md](hwsw_integration/0_RUN/README.md)).

| Browser live caption page | OLED caption frame (rendered preview) |
| --- | --- |
| ![Live caption UI](voice-visualization/voice-visualization/data/validation/current_live_ui.png) | ![OLED caption preview](hwsw_integration/CPU/preview/oled1_caption.png) |

## 5. Speech-to-Text

| Path | Engine | Mode | Notes |
| --- | --- | --- | --- |
| Offline replay | faster-whisper `small` | Prerecorded file, word timestamps | [config/stt.yaml](voice-visualization/voice-visualization/config/stt.yaml) |
| Browser live | faster-whisper `base` (prepared locally), beam 1, 4 CPU threads | 0.5 s chunks, 3 s partials, 0.6 s silence endpoint, 8 s utterance cap | [config/live.yaml](voice-visualization/voice-visualization/config/live.yaml) |
| Device (CPU server) | faster-whisper `small`, int8, CPU | Utterance-level, partial and final results | [hwsw_integration/CPU/](hwsw_integration/CPU/README.md) |
| Device (STT tests) | faster-whisper `small`; SenseVoice-Small int8 (sherpa-onnx); Korean streaming Zipformer (sherpa-onnx) | Utterance-level or true streaming | [hwsw_integration/STT/](hwsw_integration/STT/README.md) |

The repository does not contain a word or character error rate benchmark for these engines. The recorded measurements concern processing speed and alignment coverage (Section 11).

## 6. Speech Emotion Recognition

**Task.** Seven-way utterance-level classification with the label order happiness, angry, disgust, fear, neutral, sadness, surprise.

**Data.** A Korean dialogue speech corpus with five annotators per recording (fourth- and fifth-year releases; structure documented in [docs/dialogue-emotion-dataset.md](voice-visualization/voice-visualization/docs/dialogue-emotion-dataset.md)). The SER experiments use 43,975 recordings: 30,805 for training in the full-data condition, 6,585 for development, and 6,585 for test. The soft target for a recording is the distribution of the five votes over the seven labels. Hard-label metrics are computed on the 5,481 test recordings where at least three of five annotators agree. Recording identifiers are not speaker identifiers, so the split is not speaker-independent. The audio and labels are not distributed in this repository.

**Training subsets.** Six subsets test whether filtering by annotator agreement or class balancing helps ([report_before_calibration.md](voice-visualization/voice-visualization/fine%20tuning/results/ser-calibration-abstention-2026-10-21/report_before_calibration.md)):

| ID | Definition | Train recordings |
| --- | --- | ---: |
| D0 | All recordings, original soft labels, no agreement filter or balancing | 30,805 |
| D1U | Unanimous (5/5) only, unbalanced | 9,617 |
| D1B | Unanimous only, class-balanced loss | 9,617 |
| D2 | Unanimous + 4:1 votes with at most one non-neutral type | 13,346 |
| D3 | Unanimous + all 4:1 votes | 17,515 |
| D4 | Unanimous + non-neutral-4 / neutral-1 only | 12,199 |

**Presentation.** Accepted predictions are mapped to one emoji above the caption (happiness, sadness, angry, neutral, fear, surprise each map to a Twemoji 14.0.2 asset; disgust is suppressed because the confirmed emoji set has no counterpart). Uncertain or invalid inputs produce no new emoji and are never converted into a neutral prediction. The mapping is a provisional engineering choice ([config/ser-emoji-mapping.json](D0_embedding/config/ser-emoji-mapping.json), [docs/final-emoji-pipeline.md](voice-visualization/voice-visualization/docs/final-emoji-pipeline.md)); speech-to-emoji suitability has not been evaluated with listeners.

## 7. wav2vec2 Embedding and MLP Classifier

**Encoder (frozen).** `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim`, revision `6eba34a2485ea31cb03600241787c3a5edab8626`. Audio is converted to mono, resampled to 16 kHz with polyphase resampling, and normalized by the model's feature extractor. The utterance embedding is the time average of the last hidden state over the full recording:

$$\mathbf{e} = \frac{1}{T}\sum_{t=1}^{T}\mathbf{h}_t \in \mathbb{R}^{1024}.$$

The encoder also exposes valence/arousal (VA) regression outputs, which define two alternative inputs: **VA-only** (2-D) and **VA+Embedding** (1026-D).

**Head.** Features are standardized with training-set statistics, $\mathbf{z} = (\mathbf{e}-\boldsymbol{\mu})/\boldsymbol{\sigma}$ (std floor $10^{-6}$). The selected head is a one-hidden-layer MLP:

$$\mathbf{p} = \mathrm{softmax}\big(W_2 \tanh(W_1\mathbf{z} + \mathbf{b}_1) + \mathbf{b}_2\big),\qquad W_1 \in \mathbb{R}^{64\times 1024},\; W_2 \in \mathbb{R}^{7\times 64}.$$

It is trained by full-batch optimization of the soft-label cross-entropy $\mathcal{L} = -\sum_{k=1}^{7} y_k \log p_k$, where $y_k$ is the fraction of annotator votes for class $k$ (D0: learning rate 0.0015, weight decay $10^{-4}$, at most 150 epochs, patience 20, seed 20261015). Four candidates (linear and MLP64 heads on Embedding and on VA+Embedding) were trained; for each input the head with the lowest development soft cross-entropy was selected before any test evaluation ([protocol.json](D0_embedding/fine%20tuning/results/embedding-7emotion-2026-10-15/heads/protocol.json), [selection_before_test.json](D0_embedding/fine%20tuning/results/embedding-7emotion-2026-10-15/heads/selection_before_test.json)). The encoder was not fine-tuned. The deployed model is the D0 Embedding MLP64 head; its normalization statistics are stored inside the checkpoint.

## 8. Probability Calibration and Abstention

**Temperature scaling.** For logits $\mathbf{s}$, calibrated probabilities are $p_k = \exp(s_k/T)/\sum_j \exp(s_j/T)$ with a single scalar $T > 0$ fitted by minimizing soft-label negative log-likelihood on one half of the original development set (3,285 recordings, stratified by year and label). For the deployed D0 Embedding head, $T = 1.052$. Temperature scaling preserves the argmax, so unrestricted accuracy and confusion matrices are unchanged ([protocol.json](voice-visualization/voice-visualization/fine%20tuning/results/ser-calibration-abstention-2026-10-21/protocol.json)).

**Abstention.** With $p_{(1)} \ge p_{(2)}$ the two largest probabilities, a prediction is displayed only if

$$p_{(1)} \ge c \quad\text{and}\quad p_{(1)} - p_{(2)} \ge m.$$

Two policies are evaluated: the fixed engineering default $(c, m) = (0.65, 0.15)$, and a development-selected policy chosen on the other development half (3,300 recordings) to maximize coverage subject to at least 80% majority-label accuracy and at least 100 accepted recordings, searched over $c \in \{0.20, 0.25, \dots, 0.95\}$ and $m \in \{0.00, 0.05, \dots, 0.50\}$. For the calibrated D0 Embedding head this selects $(c, m) = (0.40, 0.10)$ ([parameters_before_test.json](D0_embedding/fine%20tuning/results/ser-calibration-abstention-2026-10-21/parameters_before_test.json)). In addition, the inference bundle rejects audio shorter than 0.6 s, longer than 60 s, or with RMS below 0.008, and returns `uncertain` or `unavailable` instead of a label.

The development set had already been used for checkpoint selection, so the calibration half is not fresh validation data, and the 80% target is an engineering target rather than a statistical guarantee on test data.

## 9. Microphone Array and Sound Direction Estimation

**Geometry and convention.** Four INMP441 microphones are mounted on the wearable; directions are defined from the wearer's viewpoint, with MIC1 and MIC2 on the right and MIC3 and MIC4 on the left, independent of the electrical I2S left/right slots ([hwsw_integration/CPU/pc/direction.py](hwsw_integration/CPU/pc/direction.py)).

**Estimator.** Each channel is filtered by a causal fourth-order Butterworth high-pass filter at 150 Hz (two RBJ biquad sections, [filters.py](hwsw_integration/CPU/pc/filters.py)); in the recorded quiet room, 65 to 96% of the energy lay below 80 Hz. Mean-square energies $P_i$ over about 0.5 s (32 packets of 256 samples) are corrected by a per-microphone noise power $N_i$ estimated from a speech-free recording at the same location. With left and right group energies

$$P_L = \tfrac{1}{2}(P_3 + P_4),\qquad P_R = \tfrac{1}{2}(P_1 + P_2),\qquad D = 10\log_{10}\frac{P_L + 10^{-10}}{P_R + 10^{-10}}\ \text{dB},$$

the decision is LEFT if $D - o > \tau$, RIGHT if $D - o < -\tau$, and CENTER otherwise, where $o$ is the median $D$ of center-source calibration windows (correcting sensitivity and fit asymmetry) and $\tau$ is a symmetric threshold. Windows whose noise-corrected level is below a floor (twice the 95th-percentile residual noise RMS) are reported as UNKNOWN. The same rule is evaluated for the single-microphone pairs MIC1/MIC3 and MIC2/MIC4.

**Threshold fitting.** Thresholds from 0 to 12 dB (0.25 dB steps; 0.05 dB around the offset) are scored by three-class macro-F1 on calibration windows, with ties broken by balanced accuracy and then by the lower threshold ([MIC/README.md](hwsw_integration/MIC/README.md)). The combined runner (`0_RUN`) uses the MIC1/MIC3 pair with $o = -0.67$ dB and $\tau = 1.1$ dB by default; the standalone CPU server still defaults to all four microphones with an uncorrected 3 dB threshold, and both values can be set on the command line.

The energy ratio indicates which side is louder; it does not localize or identify a talker, and it is not a beamformer. The two I2S buses have independent clocks and are not sample-synchronized, so time-difference methods are not used in this version.

## 10. ESP32 and Dual OLED Integration

**Hardware** ([hardware/ESP32S3_4MIC_2OLED_circuit.html](hardware/ESP32S3_4MIC_2OLED_circuit.html)):

| Subsystem | Implementation |
| --- | --- |
| MCU | ESP32-S3, ESP-IDF firmware ([hwsw_integration/CPU/firmware/main/main.c](hwsw_integration/CPU/firmware/main/main.c)) |
| Microphones | 4 x INMP441 on two I2S peripherals (MIC1/2: BCLK 4, WS 5, SD 6; MIC3/4: BCLK 12, WS 11, SD 10), Philips format, 32-bit stereo slots, 16 kHz, one acquisition task per bus |
| Displays | 2 x SSD1306 128x64 on separate I2C buses (OLED1: GPIO17/18; OLED2: GPIO19/20, which overlap native USB) |
| Power | 3.7 V Li-Po, TP4056 charger, MT3608 boost to 5 V, on-board 3.3 V regulator for microphones and displays |

**Protocol** (TCP wire format v1, little-endian, [protocol.py](hwsw_integration/CPU/pc/protocol.py)). The device authenticates once with a 32-byte token. Audio packets carry magic `VOV1`, kind, bus index, sample count (up to 256), sequence number, and first-sample index, so that gaps and reordering are detectable on the PC. Two audio kinds exist: raw PCM (two channels per bus) and an **energy stream** in which the ESP32 applies the 150 Hz high-pass filter and sends only two float32 mean-square values per bus per packet. The energy stream reduces Wi-Fi payload by roughly 37x and is the default for direction estimation. The PC returns display packets containing a screen index, a revision number, and a 1,024-byte 1-bit framebuffer. The token is not encrypted; the protocol is intended for trusted local networks.

**Rendering.** All glyph layout is done on the PC (Korean font rendering, line breaking, markers, emoji outlines, direction arrows), so the firmware needs no Korean font. In the combined STT+SER mode, OLED2 shows the caption and OLED1 shows the emoji, with an arrow on the left or right side when the direction estimate is LEFT or RIGHT ([hwsw_integration/0_RUN/README.md](hwsw_integration/0_RUN/README.md)).

![OLED emotion and direction preview](hwsw_integration/CPU/preview/oled2_emotion.png)

*Rendered OLED frame from the demo backend (direction arrow and emotion icon).*

### CPU implementation and GPU plan

| Item | Status |
| --- | --- |
| ESP32 capture, Wi-Fi transport, OLED output, CPU Whisper recognition on PC | Implemented; run on the physical board (firmware build and flash, Wi-Fi authentication, demo captions, MIC1 speech transcription on OLED, left/right arrows) |
| Laptop-microphone and weighted four-microphone recognition inputs | Implemented; automated tests pass; no hardware quality comparison |
| CPU-only STT + SER mode in `0_RUN` (SenseVoice transcription and SenseVoice emotion tags) | Implemented; documented to be biased toward neutral |
| SER with the D0 Embedding head on CPU | Implemented in the inference bundle and browser live path; CPU latency measured (Section 11.5) |
| Colab GPU server for Whisper + D0 SER (`0_RUN`, `remote-d0` mode) | Experimental: notebook and client exist; no latency or accuracy measurements are stored in this repository |
| Colab GPU notebooks for the browser live path and full-recording runs | Prepared; the full-recording GPU run is recorded as not executed (`full_gpu_execution_verified: false`) |
| Integrated GPU backend for the device pipeline (authenticated encrypted transport, session handling, timeouts, tests) | Planned only; see [hwsw_integration/GPU/README.md](hwsw_integration/GPU/README.md) |

## 11. Experimental Methodology and Results

All results below are taken from files in this repository. Unless stated otherwise they are offline evaluations on recorded data.

### 11.1 SER: input representation and training subset

Common test set, hard labels where at least 3 of 5 annotators agree (n = 5,481), argmax prediction without abstention. WA is overall accuracy; UA is the unweighted mean of per-class recall. Selected rows from the full 18-configuration table in [report_before_calibration.md](voice-visualization/voice-visualization/fine%20tuning/results/ser-calibration-abstention-2026-10-21/report_before_calibration.md) and [metrics.csv](voice-visualization/voice-visualization/fine%20tuning/results/ser-comparison-2026-10-21/metrics.csv):

| Training subset | Input | WA | UA | Macro-F1 | Weighted-F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Class prior (baseline) | none | 0.4229 | 0.1429 | 0.0849 | n/a |
| D0 | VA-only (2-D, MLP16) | 0.4472 | 0.1700 | 0.1291 | 0.3175 |
| **D0** | **Embedding (1024-D, MLP64), deployed** | **0.7006** | **0.6109** | **0.6414** | **0.6935** |
| D0 | VA+Embedding (1026-D, MLP64) | 0.6990 | 0.6075 | 0.6439 | 0.6920 |
| D1B | Embedding | 0.6220 | 0.5798 | 0.5638 | 0.6294 |
| D3 | Embedding | 0.6648 | 0.6530 | 0.6245 | 0.6701 |
| D3 | VA+Embedding | 0.6701 | 0.6562 | 0.6300 | 0.6744 |

On the full test set (n = 6,585, soft labels) the D0 Embedding head reaches soft cross-entropy 1.1998 and Brier score 0.2318, against 1.6770 and 0.4328 for the class prior ([summary.json](D0_embedding/fine%20tuning/results/embedding-7emotion-2026-10-15/heads/summary.json)). The VA dimensions alone carry little categorical information in this corpus; adding them to the embedding does not change performance materially. Agreement-filtered subsets raise recall on minority classes (higher UA for D3) at the cost of overall accuracy.

![SER confusion matrices](voice-visualization/voice-visualization/fine%20tuning/results/ser-comparison-2026-10-21/confusion_matrices_primary.png)

*Confusion matrices (counts and row-normalized rates) for all 18 configurations on the common majority-label test set.*

### 11.2 Calibration

D0 Embedding head, test set, 15-bin expected calibration error (ECE) of the top-class probability ([summary.json](voice-visualization/voice-visualization/fine%20tuning/results/ser-calibration-abstention-2026-10-21/D0_embedding/summary.json)):

| Probabilities | Soft NLL | Soft Brier | Soft top-ECE | Soft classwise-ECE | Hard top-ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw | 1.1998 | 0.2318 | 0.0170 | 0.0119 | 0.0953 |
| Temperature-scaled (T = 1.052) | 1.1984 | 0.2315 | 0.0105 | 0.0109 | 0.1117 |

"Soft" metrics compare predictions with the annotator vote distribution; "hard" top-ECE compares confidence with majority-label correctness. The head is already close to calibrated with respect to vote fractions, and the fitted temperature is near 1. Because majority labels are more predictable than individual votes, hard-label reliability lies above the diagonal (the model is under-confident about the majority label), which a single temperature fitted to soft labels does not correct.

![Reliability diagram](voice-visualization/voice-visualization/fine%20tuning/results/ser-calibration-abstention-2026-10-21/D0_embedding/reliability.png)

### 11.3 Abstention: coverage versus accuracy

D0 Embedding head, test set. Coverage is the fraction of recordings for which an emotion is displayed. Conditional metrics are computed on displayed majority-label recordings; effective metrics count held recordings as errors over all 5,481 majority-label recordings.

| Policy | Coverage (all 6,585) | Displayed (majority) | Conditional WA | Conditional UA | Conditional Macro-F1 | Effective WA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No abstention | 1.000 | 5,481 | 0.7006 | 0.6109 | 0.6414 | 0.7006 |
| Raw, fixed (c = 0.65, m = 0.15) | 0.367 | 2,234 | 0.9033 | 0.8102 | 0.8549 | 0.3682 |
| Calibrated, fixed (c = 0.65, m = 0.15) | 0.335 | 2,053 | 0.9113 | 0.8259 | 0.8668 | 0.3414 |
| Calibrated, dev-selected (c = 0.40, m = 0.10) | 0.741 | 4,218 | 0.7869 | 0.7064 | 0.7460 | 0.6055 |

The fixed default displays about one third of utterances with roughly 90% accuracy on displayed items; the development-selected policy displays about three quarters with roughly 79%. The development target of 80% was nearly but not exactly met on test. Per-class coverage is uneven (for the raw fixed policy, 58% of sadness but 17% of surprise and 19% of neutral recordings are displayed).

### 11.4 Direction estimation

Recorded calibration trials, 10 s each, speech played from a loudspeaker at microphone height at 0.5 m, 150 Hz high-pass filter, noise profile from a speech-free recording in the same room, energy-stream mode. Scores are over 0.5 s windows (152 windows from 8 trials: 3 left, 3 center, 2 right), from [mic_comparison_report.json](hwsw_integration/MIC/data/10sec_energy/mic_comparison/mic_comparison_report.json):

| Microphones | Rule | Offset o (dB) | Threshold τ (dB) | Accuracy | Balanced acc. | Macro-F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| All four | Initial default | 0 | 3.0 | 0.434 | 0.430 | 0.385 |
| All four | Fitted | -0.19 | 0.95 | 0.796 | 0.792 | 0.856 |
| MIC1 / MIC3 | Fitted (`0_RUN` default) | -0.67 | 1.10 | 0.842 | 0.833 | 0.900 |
| MIC2 / MIC4 | Fitted | +0.27 | 0.70 | 0.737 | 0.746 | 0.797 |

An earlier session on the same day without the energy-stream mode (`MIC/data/10sec`, 165 windows, 9 trials) gave lower fitted accuracy for all four microphones (0.703 with $o = -1.14$ dB, $\tau = 0.4$ dB; [threshold_report.json](hwsw_integration/MIC/data/10sec/analysis/threshold_report.json)). In that session the 3 dB default classified every speech window as CENTER, because the measured left/right differences are only a few dB on this geometry.

These are calibration scores: the offset and threshold were fitted on the same windows, consecutive windows are not independent repetitions, and no separate validation trials were recorded (`validation: null` in the reports). The scores are therefore optimistic and limited to one distance, one room, and loudspeaker playback.

### 11.5 Processing speed on CPU

| Measurement | Condition | Result | Source |
| --- | --- | --- | --- |
| Browser live captions | 8 s recorded Korean PCM fed in real-time chunks; faster-whisper `small` + pYIN pitch | 47.33 s processing, RTF 5.92 | [docs/ahn-live.md](voice-visualization/voice-visualization/docs/ahn-live.md) |
| Browser live captions | Same audio; faster-whisper `base` + warmed YIN | 18.62 s, RTF 2.33; 5 of 19 words with complete syllable alignment | [docs/ahn-live.md](voice-visualization/voice-visualization/docs/ahn-live.md) |
| Full pipeline with SER | 15.872 s Korean recording; STT, CTC alignment, Ahn mapping, D0 SER, all on CPU | RTF 17.58; both final utterances held as uncertain | [execution_summary.json](voice-visualization/voice-visualization/fine%20tuning/results/provisional-full-pipeline-2026-10-15/execution_summary.json) |
| SER head only | Cached features, batch 1, 300 repeats | median 0.047 ms | [head_summary.csv](voice-visualization/voice-visualization/fine%20tuning/results/ser-latency-2026-10-21/head_summary.csv) |
| SER encoder + head | One recording cropped to 1 / 3 / 5 s, warmed, 4 threads, 5 repeats | median 1.06 / 2.50 / 4.54 s (RTF 1.06 / 0.83 / 0.91) | [audio_summary.csv](voice-visualization/voice-visualization/fine%20tuning/results/ser-latency-2026-10-21/audio_summary.csv) |

The two live-caption runs change several settings at once and do not isolate the effect of any single change. All CPU configurations measured with syllable alignment are slower than real time, which is the motivation for the GPU plan in Section 10.

### 11.6 Korean syllable alignment coverage

On the offline lecture recording (1,629 canonical words, 4,752 expected Hangul syllables), CTC alignment placed 3,659 syllables (77.0%); 966 words were fully aligned, 515 partially aligned, and 129 pure-Hangul words not aligned at all ([milestone_6_alignment_report.md](voice-visualization/voice-visualization/data/validation/milestone_6_alignment_report.md)). Coverage is not boundary accuracy, and the planned human review of alignment quality (Milestone 6.5) has 0 of 50 items completed.

## 12. Repository Structure

```text
VOVI-1.0/
├─ voice-visualization/voice-visualization/   Caption research prototype
│  ├─ backend/          ASR, CTC alignment, acoustic features, Ahn mapping, live session, SER providers
│  ├─ frontend/         Replay and live caption pages, emoji assets
│  ├─ config/           STT, alignment, live, emotion, and emoji policy configuration
│  ├─ docs/             Live implementation, SER comparison, dataset, GPU latency plan
│  ├─ fine tuning/      SER training, calibration, abstention, latency results
│  ├─ data/validation/  Milestone reports and UI captures
│  ├─ notebooks/        Colab GPU notebooks (experimental)
│  └─ scripts/, tests/
├─ D0_embedding/       Portable inference bundle for the deployed SER head
├─ hardware/           Circuit (HTML) and early firmware sketch, design notes
└─ hwsw_integration/
   ├─ CPU/             ESP-IDF firmware, PC server (protocol, direction, filters, mixing, rendering), tests
   ├─ MIC/             Direction measurement tools, recorded CSV data, threshold and pair reports
   ├─ STT/             faster-whisper, SenseVoice, Zipformer caption tests on OLED2
   ├─ SER/             SER bundle copy, SenseVoice emotion tags, wav2vec2 head comparisons
   ├─ Ahn/             Standalone speech-style rule engine for the device path
   ├─ 0_RUN/           Combined STT + SER + direction runner (CPU and experimental Colab modes)
   └─ GPU/             Planned GPU integration (design notes only)
```

Detailed documentation (mostly in Korean) is kept next to the code: [GETTING_STARTED_KO.md](hwsw_integration/GETTING_STARTED_KO.md), [CPU/README.md](hwsw_integration/CPU/README.md), [MIC/README.md](hwsw_integration/MIC/README.md), [STT/README.md](hwsw_integration/STT/README.md), [0_RUN/README.md](hwsw_integration/0_RUN/README.md), [Ahn/README.md](hwsw_integration/Ahn/README.md), [D0_embedding/README_KO.md](D0_embedding/README_KO.md), [hardware/README.md](hardware/README.md), and the caption prototype [README](voice-visualization/voice-visualization/README.md) with its milestone reports. The SER data-subset comparison is written up in [docs/ser-dataset-model-comparison-2026-10-21.md](voice-visualization/voice-visualization/docs/ser-dataset-model-comparison-2026-10-21.md).

## 13. Installation and Reproducibility

The development environment was Windows with PowerShell and a single Python virtual environment at the repository level. The commands below are given in POSIX form relative to the repository root; the `.cmd` wrappers in the subfolders are the Windows equivalents.

**SER inference bundle** ([D0_embedding/README_KO.md](D0_embedding/README_KO.md)):

```bash
cd D0_embedding
python -m pip install -r requirements.txt
python verify_bundle.py
python infer.py path/to/audio.wav --device cpu --calibrated --policy dev
```

**Caption research prototype** ([docs/ahn-live.md](voice-visualization/voice-visualization/docs/ahn-live.md)):

```bash
cd voice-visualization/voice-visualization
python -m pip install -r requirements.txt -r requirements-alignment.txt
python scripts/prepare_live_model.py --model base
python scripts/serve_live.py --port 8000      # then open http://127.0.0.1:8000/frontend/live.html
python -m unittest discover -s tests -v
```

**Device pipeline on CPU** ([hwsw_integration/CPU/README.md](hwsw_integration/CPU/README.md)), from `hwsw_integration/`:

```bash
python -m pip install -r CPU/pc/requirements.txt faster-whisper
export VOVI_TOKEN=<token configured in the firmware>
cd CPU
python -m pc.server --device cpu --host 0.0.0.0 --backend whisper --model small --compute-type int8 \
    --port 8765 --token "$VOVI_TOKEN" --stt-input laptop
```

`--backend demo` checks the connection and display without speech recognition. Firmware is built with ESP-IDF from `hwsw_integration/CPU/firmware` (`idf.py build`, `idf.py -p <PORT> flash monitor`); Wi-Fi credentials, the PC address, and the token are set through `menuconfig`.

**Reproducibility notes.**

- Model weights (`*.safetensors`, `*.pt`, `*.onnx`) and all speech data are excluded from version control. The pinned encoder revision can be downloaded from its public source; the trained head checkpoint (`embedding_mlp64.pt`) and the emotion corpus are not included, so SER training and evaluation cannot be rerun from a fresh clone. The stored predictions, logits, confusion matrices, calibration bins, and SHA-256 manifests allow the reported metrics to be re-aggregated.
- `requirements-tested.txt` in the SER bundle records the CPU environment used for measurement.
- Some stored metadata (for example `model_snapshot.json` and latency metadata) contains absolute paths from the original Windows machine; they are provenance records and are not used at run time.
- Direction measurements require the physical device; the raw CSV files and metadata for every trial are in `hwsw_integration/MIC/data/`.

## 14. Limitations and Development Status

- **No user evaluation.** The comprehensibility and usefulness of speech-style markers, emotion emoji, and direction arrows for DHH users have not been tested. Prepared survey materials for emoji suitability have no responses.
- **Alignment and caption quality not validated by listeners.** Milestone 6.5 human alignment review is deferred, not passed.
- **SER generalization.** The test split is an internal holdout without speaker identifiers; it was inspected in earlier experiments and is not an external or speaker-independent evaluation. The embedding also encodes speaker and content information, so performance gains cannot be attributed to emotion cues alone. Performance on live microphone speech with ASR errors is unmeasured.
- **Emotion presentation is provisional.** The emotion-to-emoji mapping is a semantic engineering choice; disgust is suppressed; confidence is not converted into intensity.
- **Direction estimation.** Calibration-only scores at a single distance and room, with loudspeaker playback and no independent validation; front/back is not distinguishable with this energy-ratio method; overlapping talkers are not handled; the two I2S buses are not synchronized.
- **Latency.** CPU processing with syllable alignment is slower than real time in all recorded configurations. Final Ahn captions replay word timing after processing; they are not synchronized with the speaker's current mouth movements. End-to-end microphone-to-OLED latency has not been measured.
- **Display.** The 1-bit OLEDs cannot render the pitch-color mapping and only approximate font weight. OLED2 shares pins with the ESP32-S3 native USB interface.
- **GPU.** The Colab paths are experimental and unmeasured; the integrated GPU backend described in `hwsw_integration/GPU` is not implemented.
- **Security.** The device protocol uses an unencrypted shared token and is intended only for trusted local networks.

### Development notes

Several documents in this repository (for example [hardware/README.md](hardware/README.md) and [voice-visualization/voice-visualization/AGENTS.md](voice-visualization/voice-visualization/AGENTS.md)) were written as working instructions for an AI coding agent during development; they record the implementation constraints that were applied and are kept unchanged.
