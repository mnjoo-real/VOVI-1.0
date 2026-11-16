# Milestone 6.5A playback integrity audit and fix

AUTOMATED FIX VERIFIED; HUMAN PLAYBACK SPOT CHECKS PENDING

speech_full.wav contains ID3 MPEG Layer III compressed bytes, not PCM WAV. Native Chrome seeking reports the requested media time while decoded playback samples come from an earlier source location. The old browser test checked currentTime, not waveform/source samples.

Option B: FLOAT PCM WAV excerpts from unchanged soundfile-decoded source samples, with explicit absolute sample origin and local word/context/candidate/accepted coordinates. Native player loads the event-specific PCM source and awaits metadata and seek completion. No normalization, stretching, resampling, transcript or timing changes.

Production/audio/canonical/alignment/acoustic/rendering hashes remain unchanged. Same 50 canonical IDs and original absolute times retained.

First item: `word_0160_0001` — 향후의; word 440.760–441.360 s; context 440.160–441.960 s.

Clip source origin: 440.159977324 s; word local 0.600022676–1.200022676 s.

## Coordinate contract

| Field / source | Coordinates |
|---|---|
| Production words and syllables | Full-recording absolute |
| Production debug data | Debug-rebased; excluded from review |
| Review start/end/context and candidate/accepted times | Full-recording absolute |
| Explicit `*_local_start/end` | Absolute minus PCM clip sample origin once |
| Browser `audio.currentTime` | Event PCM clip-local |

## Evidence

Structural and exact-source-sample validator: PASS for 50 items.

Chrome decoded clip samples, actual rendered PCM, and requested playback intervals: PASS.

First 10 automated browser checks and every category: PASS. Actual human listening: PENDING; no manual checks are fabricated.

Old review and annotation files are preserved with hashes in `milestone_6_5_superseded.json`. Old URL is blocked; old answers are not imported. Corrected state starts with 0 completed and blank judgments.

One original canonical word has a zero-duration timestamp: [{"canonical_id": "word_0145_0003", "text": "있거든요", "start": 410.06, "end": 410.06}]. Whole-word playback is explicitly disabled there; context and measured candidates remain available.

http://127.0.0.1:8000/frontend/alignment.html?review=milestone_6_5r

Developer coordinates: append `&debug=1`; specific item: append `&item=0` (zero-based).

Export `milestone_6_5r_annotations.json`. Do not resume alignment judgments automatically or reuse previous responses.

## Required manual playback spot checks

| Item | Canonical ID | Word | Categories |
|---|---|---|---|
| 1 | word_0160_0001 | 향후의 | accepted_normal |
| 2 | word_0327_0001 | 그 | accepted_normal |
| 3 | word_0338_0005 | 모습 | accepted_normal |
| 4 | word_0308_0002 | 이루고 | accepted_normal |
| 5 | word_0014_0001 | 인정도 | accepted_normal |
| 6 | word_0027_0007 | 갖다 | accepted_normal |
| 7 | word_0027_0004 | 결과문을 | accepted_normal |
| 8 | word_0456_0006 | 게 | accepted_normal |
| 9 | word_0122_0004 | 취업을 | accepted_short |
| 10 | word_0442_0002 | 하는 | accepted_short |
| 17 | word_0270_0001 | 바로 | accepted_boundary_near |
| 23 | word_0015_0007 | 거예요 | rejected_80_150ms, partial_word |
| 24 | word_0047_0003 | 100원입니다 | rejected_80_150ms, low_posterior, partial_word |
| 27 | word_0126_0001 | 제가 | rejected_80_150ms, unaligned_word |
| 31 | word_0207_0001 | 가장 | accepted_boundary_near, rejected_over_150ms, partial_word |

## Definition of Done

1. **PASS** — Bug reproduced.
2. **PASS** — Root cause identified.
3. **PASS** — All timestamp coordinate systems explicitly documented.
4. **PASS** — One authoritative playback-coordinate model is used.
5. **PASS** — canonical_id maps to correct production word.
6. **PASS** — Displayed word text matches canonical word.
7. **PASS** — Word playback uses correct source interval.
8. **PASS** — Context playback contains target word.
9. **PASS** — Accepted syllable playback uses correct interval.
10. **PASS** — Rejected candidate playback uses correct candidate interval.
11. **PASS** — No full/debug/local timestamp mixing remains.
12. **PASS** — Review-set structural validator passes all items.
13. **PENDING** — First 10 items manually checked in Chrome.
14. **PENDING** — Every review category manually spot-checked.
15. **PASS** — Previous human-review state is isolated.
16. **PASS** — Corrected review starts at 0 completed.
17. **PASS** — Production alignment files remain unchanged.
18. **PASS** — Production hashes remain unchanged.
19. **PASS** — All Python tests pass.
20. **PASS** — All frontend tests pass.
21. **PASS** — Real-browser playback validation passes.

THE PREVIOUS MILESTONE 6.5 HUMAN REVIEW VERSION MUST NOT BE USED.
HUMAN REVIEW MAY RESTART ONLY WITH THE CORRECTED REVIEW VERSION.
