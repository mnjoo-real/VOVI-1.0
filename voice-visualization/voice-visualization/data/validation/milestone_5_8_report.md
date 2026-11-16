# Milestone 5.8 continuous F0 production migration

Authorization: RECOMMEND_MIGRATION_TO_CONTINUOUS; 56/56 reviewed.
Continuous tracking was selected after technical comparison and researcher listening validation. This is engineering validation, not a formal user study or proof of scientific superiority.
Archive: milestone_5_8_isolated_archive/ (exact isolated full/debug timelines, config and affected reports).

Pitch-dependent production changes:
```json
{
  "old_mode": "isolated",
  "new_mode": "continuous",
  "old_pitch": {
    "min": 101.40847938173854,
    "median": 226.34692241356368,
    "max": 400.97481460606457,
    "valid_count": 721
  },
  "new_pitch": {
    "min": 101.40847938173854,
    "median": 227.65433896553014,
    "max": 400.97481460606457,
    "valid_count": 835
  },
  "valid_added": 118,
  "valid_lost": 4,
  "old_P": 289.3236599107488,
  "new_P": 288.32854895444115,
  "P_change": -0.9951109563076557,
  "P_change_percentage": -0.34394385741374545,
  "V": 0.06938726919145753,
  "old_emphasis_count": 14,
  "new_emphasis_count": 16,
  "colors_changed": 779,
  "null_to_colored": 117,
  "valid_to_null_white": 4
}
```

Coverage:
```json
{
  "isolated": {
    "valid_count": 721,
    "missing_count": 908,
    "valid_percentage": 44.26028238182934
  },
  "continuous": {
    "valid_count": 835,
    "missing_count": 794,
    "valid_percentage": 51.25844076120319
  }
}
```

Changed emphasis events:
```json
{
  "added_emphasis": [
    {
      "id": "word_0054_0004",
      "word": "하는",
      "start": 180.46,
      "end": 180.62,
      "old_F0": 288.48806273763967,
      "new_F0": 288.48806273763967,
      "old_P": 289.3236599107488,
      "new_P": 288.32854895444115,
      "RMS": 0.07217938081239567,
      "V": 0.06938726919145753,
      "old_emphasis": false,
      "new_emphasis": true,
      "reason": "unchanged pitch> P AND RMS>V rule with new F0 distribution and newly resolved P"
    },
    {
      "id": "word_0124_0004",
      "word": "창업을",
      "start": 362.38,
      "end": 362.8,
      "old_F0": 288.48806273763967,
      "new_F0": 288.48806273763967,
      "old_P": 289.3236599107488,
      "new_P": 288.32854895444115,
      "RMS": 0.07221408117111548,
      "V": 0.06938726919145753,
      "old_emphasis": false,
      "new_emphasis": true,
      "reason": "unchanged pitch> P AND RMS>V rule with new F0 distribution and newly resolved P"
    },
    {
      "id": "word_0205_0001",
      "word": "계속",
      "start": 515.44,
      "end": 515.7,
      "old_F0": null,
      "new_F0": 325.6927540422733,
      "old_P": 289.3236599107488,
      "new_P": 288.32854895444115,
      "RMS": 0.0968226756453413,
      "V": 0.06938726919145753,
      "old_emphasis": false,
      "new_emphasis": true,
      "reason": "unchanged pitch> P AND RMS>V rule with new F0 distribution and newly resolved P"
    }
  ],
  "removed_emphasis": [
    {
      "id": "word_0178_0003",
      "word": "번째",
      "start": 476.8,
      "end": 477.02,
      "old_F0": 290.159257083858,
      "new_F0": 261.56738199048283,
      "old_P": 289.3236599107488,
      "new_P": 288.32854895444115,
      "RMS": 0.07691194406493167,
      "V": 0.06938726919145753,
      "old_emphasis": true,
      "new_emphasis": false,
      "reason": "unchanged pitch> P AND RMS>V rule with new F0 distribution and newly resolved P"
    }
  ]
}
```

Representative color changes:
```json
{
  "newly_colored": [
    {
      "id": "word_0005_0002",
      "word": "영어로",
      "start": 28.84,
      "end": 29.94,
      "old_F0": null,
      "new_F0": 152.82122781686914,
      "old_color": "#FFFFFF",
      "new_color": "#B5D9C3",
      "RGB_distance": 102.56705123966468
    },
    {
      "id": "word_0005_0007",
      "word": "상당히",
      "start": 32.12,
      "end": 32.44,
      "old_F0": null,
      "new_F0": 135.36407982952485,
      "old_color": "#FFFFFF",
      "new_color": "#A4D0B5",
      "RGB_distance": 126.35663813191613
    },
    {
      "id": "word_0011_0002",
      "word": "50원?",
      "start": 55.16,
      "end": 55.94,
      "old_F0": null,
      "new_F0": 103.18106837793296,
      "old_color": "#FFFFFF",
      "new_color": "#85C09B",
      "RGB_distance": 169.8617084572035
    }
  ],
  "lost_to_white": [
    {
      "id": "word_0039_0002",
      "word": "됩니다",
      "start": 143.48,
      "end": 143.78,
      "old_F0": 102.5867891540234,
      "new_F0": null,
      "old_color": "#84C09B",
      "new_color": "#FFFFFF",
      "RGB_distance": 170.5813588877753
    },
    {
      "id": "word_0173_0003",
      "word": "얘기라거든요",
      "start": 467.34,
      "end": 468.06,
      "old_F0": 242.58857779956992,
      "new_F0": null,
      "old_color": "#FBEFEC",
      "new_color": "#FFFFFF",
      "RGB_distance": 25.15949125081825
    },
    {
      "id": "word_0331_0003",
      "word": "싶었거든요",
      "start": 731.5,
      "end": 732.26,
      "old_F0": 191.43371755306833,
      "new_F0": null,
      "old_color": "#DCEDE3",
      "new_color": "#FFFFFF",
      "RGB_distance": 48.30113870293329
    },
    {
      "id": "word_0377_0003",
      "word": "조금씩",
      "start": 798.6,
      "end": 799.02,
      "old_F0": 135.75615789810317,
      "new_F0": null,
      "old_color": "#A5D1B6",
      "new_color": "#FFFFFF",
      "RGB_distance": 124.67958934805648
    }
  ],
  "largest_change": [
    {
      "id": "word_0039_0002",
      "word": "됩니다",
      "start": 143.48,
      "end": 143.78,
      "old_F0": 102.5867891540234,
      "new_F0": null,
      "old_color": "#84C09B",
      "new_color": "#FFFFFF",
      "RGB_distance": 170.5813588877753
    },
    {
      "id": "word_0011_0002",
      "word": "50원?",
      "start": 55.16,
      "end": 55.94,
      "old_F0": null,
      "new_F0": 103.18106837793296,
      "old_color": "#FFFFFF",
      "new_color": "#85C09B",
      "RGB_distance": 169.8617084572035
    },
    {
      "id": "word_0444_0003",
      "word": "생각을",
      "start": 925.91,
      "end": 926.11,
      "old_F0": null,
      "new_F0": 106.81974089615274,
      "old_color": "#FFFFFF",
      "new_color": "#88C29E",
      "RGB_distance": 165.19987893458034
    }
  ],
  "near_median": [
    {
      "id": "word_0068_0003",
      "word": "400문장을",
      "start": 213.68,
      "end": 214.44,
      "old_F0": 228.31373305026437,
      "new_F0": 227.65433896553014,
      "old_color": "#FFFDFD",
      "new_color": "#FFFFFF",
      "RGB_distance": 2.8284271247461903
    },
    {
      "id": "word_0078_0004",
      "word": "공중파에서",
      "start": 238.54,
      "end": 239.42,
      "old_F0": 227.65433896553014,
      "new_F0": 227.65433896553014,
      "old_color": "#FFFEFD",
      "new_color": "#FFFFFF",
      "RGB_distance": 2.23606797749979
    },
    {
      "id": "word_0123_0005",
      "word": "되는",
      "start": 360.28,
      "end": 360.5,
      "old_F0": 226.34692241356368,
      "new_F0": 227.65433896553014,
      "old_color": "#FFFFFF",
      "new_color": "#FFFFFF",
      "RGB_distance": 0.0
    }
  ],
  "low": {
    "id": "word_0135_0005",
    "word": "믿게",
    "start": 389.04,
    "end": 389.36,
    "old_F0": 101.40847938173854,
    "new_F0": 101.40847938173854,
    "old_color": "#83BF9A",
    "new_color": "#83BF9A",
    "RGB_distance": 0.0
  },
  "high": {
    "id": "word_0173_0001",
    "word": "계속",
    "start": 466.44,
    "end": 466.84,
    "old_F0": 400.97481460606457,
    "new_F0": 400.97481460606457,
    "old_color": "#D35634",
    "new_color": "#D35634",
    "RGB_distance": 0.0
  }
}
```

Exact preservation:
```json
{
  "transcript": true,
  "STT": true,
  "timestamps": true,
  "duration": true,
  "derived": true,
  "RMS": true,
  "RMS_normalization": true,
  "font_weights": true,
  "extension_labels_markers": true,
  "global_gaps_overlap": true,
  "pause_labels_markers": true
}
```
Full/debug shared events checked: 91; result PASS.
The existing cache was validated against source SHA/config/clock/reliability before use. No ASR, RMS or production timing recalculation occurred. Isolated extraction remains available; central configuration now selects continuous.
Writes are staged and individually atomic with batch rollback on caught failure. Second migration verifies equivalent production hashes and reports no-op.

Commands:
```powershell
.\.venv\Scripts\python.exe scripts/migrate_continuous_f0.py
.\.venv\Scripts\python.exe scripts/preprocess_audio.py --input data/audio/speech_full.wav --output data/processed/speech_full_timeline.json
```

Tests:
```json
{
  "python_discovered": 120,
  "python_skipped": 1,
  "frontend_passed": 28,
  "browser": {
    "milestone": "5.8",
    "passed": true,
    "Only_STT": "PASS: unchanged plain white/500 pop-on; no Ahn cues",
    "Ahn": "PASS: production continuous colors, recomputed emphasis and unchanged independent cues/weights",
    "playback": "PASS: native debug audio, play/pause, seeking, condition switch without restart and restart",
    "spot_checks": [
      {
        "case": "debug continuous color",
        "id": "word_0253_0001",
        "source_time": 1.9500000000000546,
        "text": "\ub098\ub97c",
        "color": "#EEBFB2",
        "font_weight": 700,
        "passed": true
      },
      {
        "case": "continuous-only colored",
        "id": "word_0005_0002",
        "source_time": 28.85,
        "text": "\uc601\uc5b4\ub85c",
        "color": "#B5D9C3",
        "font_weight": 300,
        "passed": true
      },
      {
        "case": "new emphasis",
        "id": "word_0054_0004",
        "source_time": 180.47,
        "text": "\ud558\ub294",
        "color": "#F0C4B8",
        "font_weight": 700,
        "passed": true
      },
      {
        "case": "isolated-only now white",
        "id": "word_0039_0002",
        "source_time": 143.48999999999998,
        "text": "\ub429\ub2c8\ub2e4",
        "color": "#FFFFFF",
        "font_weight": 300,
        "passed": true
      },
      {
        "case": "pause",
        "id": "word_0004_0001",
        "source_time": 24.61,
        "text": "We",
        "color": "#FFFFFF",
        "font_weight": 300,
        "passed": true
      },
      {
        "case": "extension",
        "id": "word_0001_0001",
        "source_time": 13.75,
        "text": "\ub124",
        "color": "#FFFFFF",
        "font_weight": 500,
        "passed": true
      },
      {
        "case": "weight 900",
        "id": "word_0004_0002",
        "source_time": 25.490000000000002,
        "text": "are",
        "color": "#F6DED7",
        "font_weight": 900,
        "passed": true
      }
    ],
    "human_perception_claimed": false
  },
  "python_log": "milestone_5_8_python_tests.txt",
  "frontend_log": "milestone_5_8_frontend_tests.txt",
  "idempotence": "PASS: second run unchanged production hashes"
}
```

Definition of Done:
1. PASS: Official 5.7R recommendation verified
2. PASS: Isolated state archived/reproducible
3. PASS: Production mode continuous
4. PASS: Continuous track is source of truth
5. PASS: No per-word tracker reset
6. PASS: Word F0 aggregates continuous frames
7. PASS: Coverage reported
8. PASS: Continuous-only values promoted
9. PASS: No isolated-only fallback
10. PASS: New pitch min/median/max
11. PASS: P recomputed
12. PASS: Emphasis recomputed
13. PASS: Emphasis diff reported
14. PASS: Extension unchanged
15. PASS: Global gaps unchanged
16. PASS: D_space unchanged
17. PASS: Pause labels unchanged
18. PASS: RMS unchanged
19. PASS: RMS normalization unchanged
20. PASS: Font weights unchanged
21. PASS: New continuous pitch normalization
22. PASS: All pitch colors recomputed
23. PASS: Null F0 white
24. PASS: Emphasis markers consistent
25. PASS: Extension/pause markers unchanged
26. PASS: Full/debug full-speech normalization identical
27. PASS: Shared events consistent
28. PASS: Standard preprocessing defaults continuous
29. PASS: Isolated mode retained
30. PASS: Deterministic/idempotent migration
31. PASS: Main report generated
32. PASS: README documents production continuous
33. PASS: Python regressions pass
34. PASS: Frontend regressions pass
35. PASS: Real-browser Only STT passes
36. PASS: Real-browser Ahn passes
37. PASS: No Milestone 6 alignment
