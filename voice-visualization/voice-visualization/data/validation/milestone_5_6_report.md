# Milestone 5.6 foundation report



Pause labels: 1 -> 89; new boundary pauses 88. D_space remains 0.4599999999999938 s.

Old gap: segment_words computed first=0 and later max(0, original start - previous corrected end) inside each segment. Style detection read numeric word.pause_before; debug copied it without recalculation.

New gap: deterministic full adjacency (start,end,id), first null; epsilon 1e-6 s, meaningful overlap explicitly recorded. Fallbacks participate only as coarse segment intervals and remain style-ineligible. Saved segment hierarchy is unchanged.



F0 legacy: {'valid': 721, 'missing': 908, 'percentage': 44.26028238182934}; continuous: {'valid': 835, 'missing': 794, 'percentage': 51.2584407612032}. Gain 7.00 percentage points.

| Duration seconds | Total | Legacy valid (%) | Continuous valid (%) |

|---|---:|---:|---:|

| [0,0.1) | 16 | 2 (12.50) | 3 (18.75) |

| [0.1,0.2) | 208 | 49 (23.56) | 66 (31.73) |

| [0.2,0.3) | 293 | 75 (25.60) | 105 (35.84) |

| [0.3,0.5) | 457 | 227 (49.67) | 256 (56.02) |

| [0.5,1) | 510 | 301 (59.02) | 332 (65.10) |

| [1,None) | 145 | 67 (46.21) | 73 (50.34) |



Comparison, RMS quartiles, support and quality safeguards:

```json

{
  "availability_counts": {
    "both_valid": 717,
    "legacy_only": 4,
    "continuous_only": 118,
    "neither": 790
  },
  "absolute_difference_hz": {
    "count": 717,
    "method": "linear",
    "quantiles": {
      "0.5": 0.0,
      "0.9": 3.0315370180332817
    }
  },
  "relative_difference_percent": {
    "count": 717,
    "method": "linear",
    "quantiles": {
      "0.5": 0.0,
      "0.9": 1.1619440301922546
    }
  },
  "voiced_support": {
    "legacy": {
      "1": 107,
      "2": 98,
      "3": 516
    },
    "continuous": {
      "1": 110,
      "2": 118,
      "3": 607
    }
  },
  "rms_bins": [
    {
      "quartile": 1,
      "total": 396,
      "legacy_valid": 95,
      "continuous_valid": 119,
      "legacy_percentage": 23.98989898989899,
      "continuous_percentage": 30.05050505050505,
      "improvement_percentage_points": 6.0606060606060606
    },
    {
      "quartile": 2,
      "total": 396,
      "legacy_valid": 178,
      "continuous_valid": 204,
      "legacy_percentage": 44.94949494949495,
      "continuous_percentage": 51.515151515151516,
      "improvement_percentage_points": 6.565656565656567
    },
    {
      "quartile": 3,
      "total": 396,
      "legacy_valid": 210,
      "continuous_valid": 244,
      "legacy_percentage": 53.03030303030303,
      "continuous_percentage": 61.61616161616161,
      "improvement_percentage_points": 8.585858585858585
    },
    {
      "quartile": 4,
      "total": 397,
      "legacy_valid": 238,
      "continuous_valid": 268,
      "legacy_percentage": 59.949622166246854,
      "continuous_percentage": 67.50629722921914,
      "improvement_percentage_points": 7.5566750629722925
    },
    {
      "quartile": "missing_RMS",
      "total": 44,
      "legacy_valid": 0,
      "continuous_valid": 0,
      "legacy_percentage": 0.0,
      "continuous_percentage": 0.0,
      "improvement_percentage_points": 0.0
    }
  ]
}

```



Production stays isolated. Recommendation: technically recommended pending listening validation. No perceptual superiority is claimed; human listening is pending.

Migration criteria and frame timing/reliability metadata are in the JSON report. One full waveform pYIN call; strict frame-center [start,end) aggregation, no padding, unvoiced excluded; isolated backend retained. No syllable alignment implemented.



RMS max: you at 554.46 s. Top-30 first minute: 1; weight-900 first minute: 1. Contamination unresolved; requires manual listening; metadata alone does not establish non-speech energy.

Top 30 and every weight-900 interval appear in rms_top_events.json; top 15 and three first-minute context windows have listening clips. No applause boundaries invented; RMS normalization/bins/audio untouched.



New listening clips: 131; categories {'new_pauses': 88, 'f0_comparison': 25, 'rms_top': 18}. Previous 128 review events retained with current fields. Existing validation page shows F0 A/B and pause before/after metrics, and exports them with manual judgments.

Tests: see complete Python/frontend logs and JSON G_tests. Original first-gap regression expectation intentionally updated from zero to null. Protected-field equality and full/debug consistency tested; source/debug WAV hashes unchanged.



Commands:

```powershell

.\.venv\Scripts\python.exe scripts/extract_continuous_pitch.py

.\.venv\Scripts\python.exe -m unittest discover -s tests -v

node --test tests/test_renderers.cjs tests/test_generated_timeline.cjs tests/test_mapped_renderers.cjs tests/test_validation_page.cjs

.\.venv\Scripts\python.exe scripts/validate_foundation.py

```



Definition of Done:

1. **PASS** Existing Milestone 1-5.5 tests pass

2. **PASS** Old segment-local gap implementation documented

3. **PASS** Global chronological adjacency implemented

4. **PASS** Cross-segment first words receive gaps

5. **PASS** Tiny overlaps handled explicitly

6. **PASS** Meaningful overlaps distinguishable

7. **PASS** Production gaps are global

8. **PASS** D_space unchanged

9. **PASS** Pause labels recomputed

10. **PASS** Old/new pause results reported

11. **PASS** Transcript and segment hierarchy unchanged

12. **PASS** Debug preserves full gaps

13. **PASS** Continuous full-audio F0 implemented

14. **PASS** Tracker does not restart per word

15. **PASS** Frames have source timestamps

16. **PASS** Word F0 aggregated from frames

17. **PASS** Unvoiced frames excluded from median

18. **PASS** Legacy extractor available

19. **PASS** F0 coverage comparison reported

20. **PASS** Duration-bin comparison reported

21. **PASS** RMS-bin comparison reported

22. **PASS** Sparse support compared

23. **PASS** 220 Hz test passes

24. **PASS** 440 Hz test passes

25. **PASS** Silence stays unvoiced

26. **PASS** Interval aggregation tests pass

27. **PASS** Continuous results deterministic

28. **PASS** Production F0 mode explicit

29. **PASS** No coverage-only migration

30. **PASS** If F0 changed downstream recomputed (not applicable: F0 unchanged)

31. **PASS** Unchanged F0 preserves colors/emphasis

32. **PASS** Top 30 RMS audit

33. **PASS** All weight-900 events in review metadata

34. **PASS** Applause assessed without removal

35. **PASS** Existing validation page extended

36. **PASS** Main report generated

37. **PASS** README timing semantics updated

38. **PASS** No Milestone 6 alignment
