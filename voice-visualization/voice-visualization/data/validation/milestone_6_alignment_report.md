# Milestone 6 Korean syllable alignment

ALIGNMENT TOOLING COMPLETE.

MANUAL ALIGNMENT VALIDATION NOT COMPLETED: no human judgments have been collected.

Valid-word coverage below the 95% project engineering target; no timing fallback was used.
515 partially aligned words require inspection.
Boundary deviations exist and are reported; canonical boundaries were not rewritten.
Some CTC path intervals remain shorter than 40 ms, especially final targets. Model path extents are approximate; manual boundary inspection is essential and no phonetic accuracy is claimed from coverage alone.

```json
{
  "milestone": 6,
  "totals": {
    "canonical_words": 1629,
    "pure_hangul_words": 1558,
    "expected_hangul_syllables": 4752,
    "aligned_hangul_syllables": 3659,
    "completely_unaligned_hangul_words": 129,
    "valid_word_expected_syllables": 4263,
    "valid_word_aligned_syllables": 3267,
    "partially_aligned_words": 515,
    "fully_aligned_words": 966,
    "mixed_words": 52,
    "non_hangul_words": 19,
    "unaligned_hangul_syllables": 1093,
    "coverage_percentage": 76.99915824915826,
    "valid_word_coverage_percentage": 76.63617171006334
  },
  "timing_quality": {
    "rejected_candidate_outside_word_exact": 671,
    "rejected_candidate_outside_word_tolerance": 575,
    "outside_word_exact": 651,
    "outside_segment": 102,
    "rejected_candidate_outside_segment": 458,
    "negative_duration": 0,
    "zero_duration": 0,
    "monotonicity_violations": 0,
    "overlap_count": 0,
    "within_word_monotonicity_violations": 0,
    "within_word_overlap_count": 0,
    "cross_segment_overlap_count": 0,
    "outside_word_tolerance": 0,
    "exact_in_bound_percentage": 82.20825362120799,
    "tolerance_in_bound_percentage": 100.0,
    "out_of_bound_percentage": 0.0,
    "unit_duration_quantiles_seconds": {
      "0": 0.01999999999998181,
      "0.1": 0.03999999999996362,
      "0.5": 0.0999999999999659,
      "0.9": 0.1599999999999966,
      "1": 0.7199999999999704
    },
    "units_shorter_than_40ms": 330
  },
  "coverage_by_syllable_count": {
    "1": {
      "words": 210,
      "expected_syllables": 210,
      "aligned_syllables": 151,
      "coverage_percentage": 71.9047619047619
    },
    "5+": {
      "words": 146,
      "expected_syllables": 1036,
      "aligned_syllables": 757,
      "coverage_percentage": 73.06949806949807
    },
    "2": {
      "words": 493,
      "expected_syllables": 986,
      "aligned_syllables": 787,
      "coverage_percentage": 79.81744421906694
    },
    "3": {
      "words": 524,
      "expected_syllables": 1572,
      "aligned_syllables": 1238,
      "coverage_percentage": 78.7531806615776
    },
    "4": {
      "words": 237,
      "expected_syllables": 948,
      "aligned_syllables": 726,
      "coverage_percentage": 76.58227848101266
    }
  },
  "coverage_by_duration": {
    "0.50-1.00": {
      "words": 508,
      "expected_syllables": 1632,
      "aligned_syllables": 1258,
      "coverage_percentage": 77.08333333333333
    },
    "0.30-0.50": {
      "words": 452,
      "expected_syllables": 1338,
      "aligned_syllables": 1038,
      "coverage_percentage": 77.57847533632287
    },
    "0.20-0.30": {
      "words": 288,
      "expected_syllables": 655,
      "aligned_syllables": 470,
      "coverage_percentage": 71.7557251908397
    },
    "<0.20": {
      "words": 218,
      "expected_syllables": 377,
      "aligned_syllables": 276,
      "coverage_percentage": 73.20954907161804
    },
    ">=1.00": {
      "words": 144,
      "expected_syllables": 750,
      "aligned_syllables": 617,
      "coverage_percentage": 82.26666666666667
    }
  },
  "failure_categories": {
    "outside_word_tolerance": 575,
    "low_target_posterior": 513,
    "unsupported_dictionary": 5
  },
  "aligner": {
    "provider": {
      "provider": "transformers_ctc_viterbi",
      "model": "kresnik/wav2vec2-large-xlsr-korean",
      "revision": "b4cd6581831294176816979e497b47578e23fed8",
      "resolved_revision": "b4cd6581831294176816979e497b47578e23fed8",
      "device": "cpu",
      "dtype": "float32",
      "language": "ko",
      "sample_rate": 16000,
      "vocabulary_sha256": "ec48d8d9a609b87f7d9e294083031a76552e767dd2b8bc63652aa5c2edd35ba0",
      "vocabulary_size": 1207,
      "blank_id": 1204,
      "delimiter": "|",
      "token_mapping": "direct Hangul blocks; NFD Jamo only when all constituent tokens exist; unsupported null",
      "frame_stride_samples": 320,
      "receptive_field_samples": 400,
      "blank_state_ownership": "internal acoustic blank-path states assigned to preceding target; leading/trailing blanks excluded; delimiter targets retain inter-word path ownership",
      "timestamp_convention": "target-labelled emission receptive-field centers +/- half stride; source offset added",
      "score_semantics": "mean target posterior over best-path labelled frames, not calibrated boundary confidence",
      "torch_version": "2.14.1+cpu",
      "transformers_version": "4.57.6"
    },
    "config": {
      "enabled": true,
      "provider": "transformers_ctc_viterbi",
      "model": "kresnik/wav2vec2-large-xlsr-korean",
      "revision": "b4cd6581831294176816979e497b47578e23fed8",
      "language": "ko",
      "device": "cpu",
      "dtype": "float32",
      "sample_rate": 16000,
      "context_padding_ms": 150,
      "boundary_tolerance_ms": 80,
      "overlap_epsilon_ms": 1,
      "minimum_token_posterior": 0.01,
      "unicode_normalization": "NFC",
      "torch_threads": 4
    },
    "provenance": {
      "audio_sha256": "22813dffd18136a5c5cbd1e38f71d014a73e1c9b0a0ec475f6e0b1fc1153b4bd",
      "canonical_timeline_sha256": "adacff9dc4e7de42c2206dccd0dcd598502ad3f833cb9e985b1af9c8cfc68259",
      "model": "kresnik/wav2vec2-large-xlsr-korean",
      "revision": "b4cd6581831294176816979e497b47578e23fed8",
      "config_sha256": "ed405d9fd47407014d668aba41a8ab0a2a0c5de8bc0f35b52faf0f688f65ed19",
      "software": {
        "torch": "2.14.1",
        "transformers": "4.57.6",
        "numpy": "2.5.3"
      },
      "algorithm": "canonical-ctc-viterbi-v3-blank-path-and-structural-delimiters"
    },
    "runtime_seconds": 744.2499308000042,
    "chunk_count": 471,
    "chunk_failures": [],
    "cache_reused": true,
    "scope": "full_recording",
    "rendering": "data_only_word_visualization_unchanged",
    "failure_policy": "null timestamps; no interpolation/proportional fallback",
    "non_hangul_policy": "original graphemes retained, non-alignable; no English syllabification/numeric pronunciation expansion"
  },
  "engineering_target_percentage": 95,
  "target_met": false,
  "word_category_policy": "Pure-Hangul lexical content excludes punctuation/whitespace; fully aligned refers only to written Hangul blocks, not mixed-token spoken syllables.",
  "warnings": [
    "Valid-word coverage below the 95% project engineering target; no timing fallback was used.",
    "515 partially aligned words require inspection.",
    "Boundary deviations exist and are reported; canonical boundaries were not rewritten.",
    "Some CTC path intervals remain shorter than 40 ms, especially final targets. Model path extents are approximate; manual boundary inspection is essential and no phonetic accuracy is claimed from coverage alone."
  ],
  "manual_validation": {
    "completed": false,
    "judgments": 0,
    "inspection_words": 40,
    "status": "MANUAL ALIGNMENT VALIDATION NOT COMPLETED"
  },
  "scope": "syllable timestamps only; existing word acoustics/detection/visualization unchanged",
  "full_debug_consistency": {
    "passed": true,
    "shared_words": 91,
    "independent_debug_alignment": false
  },
  "invariance": {
    "transcript": "PASS",
    "segment_timing": "PASS",
    "word_timing": "PASS",
    "global_gaps": "PASS",
    "continuous_F0": "PASS",
    "pitch_normalization": "PASS",
    "RMS": "PASS",
    "durations": "PASS",
    "duration_proxy": "PASS",
    "extension": "PASS",
    "emphasis": "PASS",
    "pause": "PASS",
    "colors": "PASS",
    "weights": "PASS",
    "markers": "PASS"
  },
  "archive": "data\\validation\\milestone_6_pre_alignment_archive",
  "cache": "data\\processed\\speech_full_syllable_alignment.json",
  "protected_audio_f0_hashes": {
    "data\\audio\\speech_full.wav": "22813dffd18136a5c5cbd1e38f71d014a73e1c9b0a0ec475f6e0b1fc1153b4bd",
    "data\\audio\\speech_debug.wav": "a910651525610276cd3db1a66d9a668d74d0a047f3df9aad16fe77359d5dcb64",
    "data\\processed\\speech_full_f0_track.npz": "1c97b95c1a4199d7d8fec2c8031805221d92a72d48571a8f6a0ce100ad2b63c8"
  },
  "tests": {
    "python_discovered": 139,
    "python_skipped": 2,
    "frontend_passed": 30,
    "browser": {
      "milestone": 6,
      "passed": true,
      "Only_STT": "PASS: unchanged plain white/500 pop-on; no Ahn cues",
      "Ahn": "PASS: production continuous colors, recomputed emphasis and unchanged independent cues/weights",
      "playback": "PASS: native debug audio, play/pause, seeking, condition switch without restart and restart",
      "spot_checks": [
        {
          "case": "debug continuous color",
          "id": "word_0253_0001",
          "source_time": 1.9500000000000546,
          "text": "나를",
          "color": "#EEBFB2",
          "font_weight": 700,
          "passed": true
        },
        {
          "case": "continuous-only colored",
          "id": "word_0005_0002",
          "source_time": 28.85,
          "text": "영어로",
          "color": "#B5D9C3",
          "font_weight": 300,
          "passed": true
        },
        {
          "case": "new emphasis",
          "id": "word_0054_0004",
          "source_time": 180.47,
          "text": "하는",
          "color": "#F0C4B8",
          "font_weight": 700,
          "passed": true
        },
        {
          "case": "isolated-only now white",
          "id": "word_0039_0002",
          "source_time": 143.48999999999998,
          "text": "됩니다",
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
          "text": "네",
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
      "human_perception_claimed": false,
      "alignment_inspection": {
        "passed": true,
        "sample_count": 40,
        "context_word_syllable_playback": "PASS",
        "next_previous": "PASS",
        "empty_judgment_export": "PASS",
        "human_judgments_written": false
      }
    },
    "cache_reuse_and_invalidation": "PASS",
    "baseline": {
      "python_discovered": 120,
      "python_skipped": 1,
      "frontend_passed": 28
    }
  },
  "status": "ALIGNMENT TOOLING COMPLETE",
  "runtime_scope": "Chunk inference/CTC/mapping; excludes model startup and audio decoding",
  "definition_of_done": [
    {
      "requirement": "Existing Milestone 1–5.8 tests pass",
      "status": "PASS"
    },
    {
      "requirement": "A real audio/text forced-alignment backend is implemented",
      "status": "PASS"
    },
    {
      "requirement": "Alignment backend/model is explicitly documented",
      "status": "PASS"
    },
    {
      "requirement": "Canonical transcript remains unchanged",
      "status": "PASS"
    },
    {
      "requirement": "Existing word timestamps remain unchanged",
      "status": "PASS"
    },
    {
      "requirement": "Hangul syllable blocks are represented as individual units",
      "status": "PASS"
    },
    {
      "requirement": "Hangul is not decomposed into exposed Jamo units",
      "status": "PASS"
    },
    {
      "requirement": "Non-Hangul text is not falsely labeled as Korean syllables",
      "status": "PASS"
    },
    {
      "requirement": "Punctuation is not assigned fabricated acoustic timing",
      "status": "PASS"
    },
    {
      "requirement": "Segment/chunk alignment is used rather than isolated per-word alignment",
      "status": "PASS"
    },
    {
      "requirement": "Canonical↔normalized text position mapping is explicit",
      "status": "PASS"
    },
    {
      "requirement": "Aligner tokenization differences are handled/documented",
      "status": "PASS"
    },
    {
      "requirement": "word.units[] schema is implemented",
      "status": "PASS"
    },
    {
      "requirement": "Units contain source-audio start/end timestamps where aligned",
      "status": "PASS"
    },
    {
      "requirement": "Alignment failures are explicitly represented",
      "status": "PASS"
    },
    {
      "requirement": "Failed units do not receive proportional synthetic timestamps",
      "status": "PASS"
    },
    {
      "requirement": "Confidence values are not fabricated",
      "status": "PASS"
    },
    {
      "requirement": "Structural alignment quality metrics are generated",
      "status": "PASS"
    },
    {
      "requirement": "Pure-Hangul unit count matches Hangul syllable count",
      "status": "PASS"
    },
    {
      "requirement": "Unit text reconstructs canonical lexical content",
      "status": "PASS"
    },
    {
      "requirement": "Aligned timestamps are monotonic or violations are reported",
      "status": "PASS"
    },
    {
      "requirement": "Negative-duration units are rejected/reported",
      "status": "PASS"
    },
    {
      "requirement": "Word-boundary deviations are measured",
      "status": "PASS"
    },
    {
      "requirement": "Segment-boundary deviations are measured",
      "status": "PASS"
    },
    {
      "requirement": "Mixed Korean/Latin/numeric policy is implemented",
      "status": "PASS"
    },
    {
      "requirement": "Full recording is authoritative for alignment",
      "status": "PASS"
    },
    {
      "requirement": "Debug alignment derives from full alignment",
      "status": "PASS"
    },
    {
      "requirement": "Debug timestamps rebase correctly",
      "status": "PASS"
    },
    {
      "requirement": "Full/debug shared units are consistent",
      "status": "PASS"
    },
    {
      "requirement": "Alignment cache is implemented",
      "status": "PASS"
    },
    {
      "requirement": "Cache provenance includes audio/transcript/model/config identity",
      "status": "PASS"
    },
    {
      "requirement": "Cache invalidation is tested",
      "status": "PASS"
    },
    {
      "requirement": "Existing timeline can be enriched without rerunning STT/acoustics",
      "status": "PASS"
    },
    {
      "requirement": "Alignment coverage report is generated",
      "status": "PASS"
    },
    {
      "requirement": "Coverage by word syllable count is generated",
      "status": "PASS"
    },
    {
      "requirement": "Coverage by word duration is generated",
      "status": "PASS"
    },
    {
      "requirement": "Failure examples are generated",
      "status": "PASS"
    },
    {
      "requirement": "Manual inspection sample is generated",
      "status": "PASS"
    },
    {
      "requirement": "Alignment inspection UI/workflow exists",
      "status": "PASS"
    },
    {
      "requirement": "Existing Only STT renderer remains unchanged",
      "status": "PASS"
    },
    {
      "requirement": "Existing Ahn renderer remains word-level and unchanged",
      "status": "PASS"
    },
    {
      "requirement": "Production F0 remains continuous and unchanged",
      "status": "PASS"
    },
    {
      "requirement": "RMS remains unchanged",
      "status": "PASS"
    },
    {
      "requirement": "Extension/emphasis/pause labels remain unchanged",
      "status": "PASS"
    },
    {
      "requirement": "Colors/font weights/markers remain unchanged",
      "status": "PASS"
    },
    {
      "requirement": "Normal automated tests require no model download",
      "status": "PASS"
    },
    {
      "requirement": "Real-model alignment run succeeds on speech_full.wav",
      "status": "PASS"
    },
    {
      "requirement": "README documents the alignment architecture and limitations",
      "status": "PASS"
    },
    {
      "requirement": "No Milestone 7 syllable acoustic mapping was implemented",
      "status": "PASS"
    }
  ]
}
```

Definition of Done:

1. PASS: Existing Milestone 1–5.8 tests pass
2. PASS: A real audio/text forced-alignment backend is implemented
3. PASS: Alignment backend/model is explicitly documented
4. PASS: Canonical transcript remains unchanged
5. PASS: Existing word timestamps remain unchanged
6. PASS: Hangul syllable blocks are represented as individual units
7. PASS: Hangul is not decomposed into exposed Jamo units
8. PASS: Non-Hangul text is not falsely labeled as Korean syllables
9. PASS: Punctuation is not assigned fabricated acoustic timing
10. PASS: Segment/chunk alignment is used rather than isolated per-word alignment
11. PASS: Canonical↔normalized text position mapping is explicit
12. PASS: Aligner tokenization differences are handled/documented
13. PASS: word.units[] schema is implemented
14. PASS: Units contain source-audio start/end timestamps where aligned
15. PASS: Alignment failures are explicitly represented
16. PASS: Failed units do not receive proportional synthetic timestamps
17. PASS: Confidence values are not fabricated
18. PASS: Structural alignment quality metrics are generated
19. PASS: Pure-Hangul unit count matches Hangul syllable count
20. PASS: Unit text reconstructs canonical lexical content
21. PASS: Aligned timestamps are monotonic or violations are reported
22. PASS: Negative-duration units are rejected/reported
23. PASS: Word-boundary deviations are measured
24. PASS: Segment-boundary deviations are measured
25. PASS: Mixed Korean/Latin/numeric policy is implemented
26. PASS: Full recording is authoritative for alignment
27. PASS: Debug alignment derives from full alignment
28. PASS: Debug timestamps rebase correctly
29. PASS: Full/debug shared units are consistent
30. PASS: Alignment cache is implemented
31. PASS: Cache provenance includes audio/transcript/model/config identity
32. PASS: Cache invalidation is tested
33. PASS: Existing timeline can be enriched without rerunning STT/acoustics
34. PASS: Alignment coverage report is generated
35. PASS: Coverage by word syllable count is generated
36. PASS: Coverage by word duration is generated
37. PASS: Failure examples are generated
38. PASS: Manual inspection sample is generated
39. PASS: Alignment inspection UI/workflow exists
40. PASS: Existing Only STT renderer remains unchanged
41. PASS: Existing Ahn renderer remains word-level and unchanged
42. PASS: Production F0 remains continuous and unchanged
43. PASS: RMS remains unchanged
44. PASS: Extension/emphasis/pause labels remain unchanged
45. PASS: Colors/font weights/markers remain unchanged
46. PASS: Normal automated tests require no model download
47. PASS: Real-model alignment run succeeds on speech_full.wav
48. PASS: README documents the alignment architecture and limitations
49. PASS: No Milestone 7 syllable acoustic mapping was implemented
