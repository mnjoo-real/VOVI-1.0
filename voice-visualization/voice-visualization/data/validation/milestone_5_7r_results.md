# Milestone 5.7 researcher listening decision support

HUMAN REVIEW COMPLETION REQUIREMENT MET
Selected 56; completed 56 (100.00%). Recommendation: RECOMMEND_MIGRATION_TO_CONTINUOUS.
Production remains isolated; no migration, threshold tuning, mapping change or Milestone 6 work occurred.

1. Review completion
```json
"HUMAN REVIEW COMPLETION REQUIREMENT MET"
```

2. Continuous F0
```json
{
  "counts": {
    "plausible": 11,
    "questionable": 1,
    "clearly_implausible": 0,
    "cannot_judge": 0
  },
  "judgeable": 12,
  "plausible_rate": 0.9166666666666666,
  "acceptable_rate": 1.0,
  "clearly_implausible_rate": 0.0,
  "voiced_speech": {
    "yes": 12,
    "no": 0,
    "unsure": 0
  },
  "judgeability_filtered_counts": {
    "plausible": 11,
    "questionable": 1,
    "clearly_implausible": 0,
    "cannot_judge": 0
  },
  "counts_note": "counts preserve actual responses; primary rates use stage-filtered judgeability and exclusions; no human answer is overwritten"
}
```

Direct disagreement preference
```json
{
  "continuous_preferred": 4,
  "legacy_preferred": 3,
  "both_plausible": 0,
  "neither_plausible": 1,
  "cannot_judge": 0
}
```

Technical coverage
```json
{
  "legacy": {
    "valid": 721,
    "missing": 908,
    "percentage": 44.26028238182934
  },
  "continuous": {
    "valid": 835,
    "missing": 794,
    "percentage": 51.2584407612032
  }
}
```

3. Pause
```json
{
  "character": {
    "clearly_meaningful": 10,
    "noticeable_unclear": 1,
    "ordinary_spacing": 0,
    "not_perceptible": 1,
    "cannot_judge": 0
  },
  "ellipsis": {
    "yes": 8,
    "maybe": 3,
    "no": 1,
    "cannot_judge": 0
  },
  "global_measurement": "structurally correct; retain global adjacency regardless of semantic judgments",
  "threshold_review": "later review may be warranted; no tuning performed"
}
```

4. RMS / applause
```json
{
  "sources": {
    "loud_speech": 13,
    "speech_plus_applause": 1,
    "speech_plus_background": 1,
    "non_speech_dominant": 0,
    "transient_noise": 0,
    "unclear": 0
  },
  "weight_defensible": {
    "yes": 14,
    "maybe": 1,
    "no": 0,
    "cannot_judge": 0
  },
  "first_minute_events": [
    {
      "canonical_id": "word_0004_0002",
      "start": 25.48,
      "judgments": {
        "rms_source": "loud_speech",
        "weight_defensible": "yes"
      },
      "applause_assessment": "not explicitly reported in this response"
    }
  ],
  "applause_status": "observed in some reviewed events",
  "recommendation": "FUTURE_NON_SPEECH_FILTERING_RECOMMENDED",
  "mapping": "retain current min/max; never automatically exclude samples"
}
```

5. Emphasis
```json
{
  "counts": {
    "clearly_emphasized": 6,
    "possibly_emphasized": 2,
    "not_emphasized": 0,
    "cannot_judge": 0
  },
  "broad_positive_rate": 1.0
}
```

6. Extension
```json
{
  "counts": {
    "clearly_elongated": 0,
    "possibly_elongated": 5,
    "not_elongated": 3,
    "cannot_judge": 0
  },
  "broad_positive_rate": 0.625,
  "limitation": "word duration-per-syllable proxy cannot localize elongated syllables"
}
```

7. Next step
```json
"B: seek explicit continuous migration approval before Milestone 6"
```

Conclusion types
```json
[
  {
    "type": "TECHNICAL FINDING",
    "text": "5.6 coverage/structural diagnostics retained; no production change"
  },
  {
    "type": "HUMAN LISTENING OBSERVATION",
    "text": "HUMAN REVIEW COMPLETION REQUIREMENT MET; counts describe supplied judgments only"
  },
  {
    "type": "PROJECT DECISION RULE",
    "text": "RECOMMEND_MIGRATION_TO_CONTINUOUS; completion >=90%, judgeable minimum 3 per F0 group, acceptable >=80%, clearly implausible <=20%, continuous+both >=legacy and neither <=continuous+both; explicit approval still required"
  }
]
```

Researcher notes (failure patterns require manual interpretation)
```json
[
  {
    "event_id": "review_5_7_word_0013_0001",
    "note": "\"어... 역시\" 라고 말하는 부분이 \"역시\"를 늘여말한 것으로 감지된 것으로 보임"
  },
  {
    "event_id": "review_5_7_word_0024_0003",
    "note": "\"어떻게 해야 될까요?\" 자체가 큰 발화"
  },
  {
    "event_id": "review_5_7_word_0171_0001",
    "note": "\"... 높습니다\" + \"예.\" + \"왜냐하면요\"로, \"높습니다\"와 \"왜냐하면\" 사이에 \"예.\"가 들어가있음\n관객들이 웃어서 \"예.\"라고 반응한 것으로 보이고 만일 관객들이 웃지 않았다면 의미있는 휴지였을 것."
  },
  {
    "event_id": "review_5_7_word_0178_0003",
    "note": "\"번째\"만 강조된 것은 아니고 앞에 오는 \"두\"와 함께 강조됨"
  },
  {
    "event_id": "review_5_7_word_0322_0001",
    "note": "\"되었습니다\" 뒤에 박수가 이어졌고 박수를 기다리기 위해 의도적으로 화자가 휴지를 만든 것이므로 '…' 를 표시하는 것이 타당해보임"
  }
]
```
