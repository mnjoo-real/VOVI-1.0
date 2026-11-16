# Milestone 6.5 tooling evidence

Tooling: **COMPLETE**. Alignment quality: **not accepted**. Human review is still required.

Production and archived Milestone 6 evidence passed SHA-256 verification. No policy was promoted.

Baseline: 3659/4752 aligned (76.99916%). 1093 unaligned.

## Failure diagnosis

{"boundary_deviation": 575, "low_posterior": 513, "aligned_boundary_near": 60, "aligned_clean": 3269, "aligned_short": 330, "unsupported_token": 5}

Boundary magnitude bins: {"80-100ms": 64, "100-150ms": 455, "150-200ms": 21, "200-300ms": 13, ">300ms": 22}

Short-duration bins: {"<20ms": 0, "20-30ms": 330, "30-40ms": 0}

## Measured experiments

| Experiment | Coverage | Added | Lost | Order / overlap violations | New neighbor conflicts |
|---|---:|---:|---:|---:|---:|
| baseline_80ms | 76.99916% | 0 | 0 | 0 / 0 | 0 |
| hard_100ms_p0.01 | 77.06229% | 3 | 0 | 0 / 0 | 0 |
| hard_120ms_p0.01 | 78.66162% | 79 | 0 | 0 / 0 | 0 |
| hard_150ms_p0.01 | 80.38721% | 161 | 0 | 0 / 0 | 0 |
| hard_200ms_p0.01 | 80.38721% | 161 | 0 | 0 / 0 | 0 |
| soft_120ms_p0.01 | 74.87374% | 1 | 102 | 0 / 0 | 0 |
| soft_150ms_p0.01 | 74.87374% | 1 | 102 | 0 / 0 | 0 |
| soft_200ms_p0.01 | 74.87374% | 1 | 102 | 0 / 0 | 0 |
| hard_80ms_p0.001 | 80.11364% | 148 | 0 | 0 / 0 | 0 |
| hard_80ms_p0.005 | 78.07239% | 51 | 0 | 0 / 0 | 0 |
| baseline_80ms | 76.99916% | 0 | 0 | 0 / 0 | 0 |
| hard_80ms_p0.02 | 75.44192% | 0 | 74 | 0 / 0 | 0 |
| hard_80ms_p0.05 | 73.80051% | 0 | 152 | 0 / 0 | 0 |

Wider tolerances alone do not establish genuine recovery. Baseline reference-word conflicts are retained and reported; Whisper word times are consistency references, not acoustic truth.

Soft experiments additionally require candidates inside canonical segments. They deliberately report baseline losses rather than hiding this conservative guard.

| Padding | Coverage | Added | Lost | Shifted >20 ms | Original inference runtime |
|---|---:|---:|---:|---:|---:|
| 0 ms | 81.18687% | 373 | 174 | 159 | 768.47 s |
| 150 ms | 76.99916% | 0 | 0 | 0 | 744.25 s |
| 300 ms | 76.68350% | 115 | 130 | 37 | 860.44 s |

150 ms reuses the saved baseline. 0/300 ms use measured real-model inference with isolated diagnostic caches. Cache replay preserves original inference runtime.

## Listening review

50 unique words. Category counts overlap: {"accepted_normal": 10, "accepted_short": 12, "accepted_boundary_near": 10, "rejected_80_150ms": 10, "partial_word": 13, "low_posterior": 9, "unaligned_word": 8, "rejected_over_150ms": 7}

`http://127.0.0.1:8000/frontend/alignment.html?review=milestone_6_5`

Export `milestone_6_5_annotations.json`; run `python scripts/analyze_alignment_validation.py --annotations data/validation/milestone_6_5_annotations.json` after copying the genuine export there.

No human annotations were generated. Current recommendation: `MORE_VALIDATION_REQUIRED`.

## Tooling Definition of Done

1. **PASS** — Baseline is archived and hashed.
2. **PASS** — Baseline coverage is independently verified.
3. **PASS** — Every Hangul syllable has a diagnostic record.
4. **PASS** — Failure taxonomy is generated.
5. **PASS** — Boundary deviations are stratified by magnitude.
6. **PASS** — Low-posterior failures are analyzed separately.
7. **PASS** — <40 ms accepted units are analyzed separately.
8. **PASS** — Unsupported token cases are fully enumerated.
9. **PASS** — A deterministic 45–55 word review set exists.
10. **PASS** — Accepted clean examples are included.
11. **PASS** — Short accepted units are included.
12. **PASS** — Boundary-near accepted examples are included.
13. **PASS** — 80–150 ms rejected examples are included.
14. **PASS** — >150 ms rejected examples are included.
15. **PASS** — Low-posterior examples are included.
16. **PASS** — Partial words are included.
17. **PASS** — Fully unaligned words are included.
18. **PASS** — Alignment review UI is Korean.
19. **PASS** — Context audio works.
20. **PASS** — Word playback works.
21. **PASS** — Individual syllable playback works.
22. **PASS** — Rejected candidate playback works.
23. **PASS** — Human judgments can be exported.
24. **PASS** — Milestone-6.5 local storage is isolated.
25. **PASS** — 80/100/120/150/200 ms sensitivity is computed.
26. **PASS** — Soft word-boundary policy is evaluated diagnostically.
27. **PASS** — Neighbor conflicts are checked.
28. **PASS** — 0/150/300 ms context padding is compared.
29. **PASS** — Posterior distribution is reported.
30. **PASS** — Posterior-threshold sensitivity is evaluated.
31. **PASS** — Production thresholds remain unchanged.
32. **PASS** — Production tolerance remains unchanged.
33. **PASS** — Counterfactual timelines do not overwrite production.
34. **PASS** — No proportional timestamp fallback exists.
35. **PASS** — No syllable acoustic features are added.
36. **PASS** — Production Milestone-6 outputs remain unchanged.
37. **PASS** — All regression tests pass.
38. **PASS** — Main diagnostic report is generated.
39. **PASS** — No Milestone 7 work is implemented.

Full per-unit evidence, posterior percentiles, unsupported-token NFC/NFD checks, experiment differences and test evidence are in [the JSON report](milestone_6_5_diagnostic_report.json).

HUMAN ALIGNMENT REVIEW IS STILL REQUIRED BEFORE ANY RECOVERY POLICY IS PROMOTED.
