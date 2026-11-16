# Milestone 5.5 diagnostic report

Diagnostics only; no production parameters, labels, measurements, or mappings were changed.

F0: 721/1629 valid (44.26%); 908 missing (55.74%).

| Duration interval (seconds) | Total | Valid F0 | Valid % |
|---|---:|---:|---:|
| [0, 0.1) | 16 | 2 | 12.50 |
| [0.1, 0.2) | 208 | 49 | 23.56 |
| [0.2, 0.3) | 293 | 75 | 25.60 |
| [0.3, 0.5) | 457 | 227 | 49.67 |
| [0.5, 1.0) | 510 | 301 | 59.02 |
| [1.0, infinity) | 145 | 67 | 46.21 |

RMS/F0 quartile-group statistics, voiced support, full per-entry classifications, and provenance are in the JSON report and f0_coverage_entries.json. Missingness causes remain unresolved without listening.

Pause threshold: 0.4599999999999938. Current labels: 1. Global-gap candidates at the SAME threshold: 126; with the current eligibility filter: 89.
There are 470 boundaries; 132 have positive gaps and 125 exceed the threshold. Production first-word gaps omit these boundaries. This may explain sparse pauses; it does not prove that all temporal gaps are perceptually meaningful.

Gap quantiles (including zeros):
```json
{
  "within_segment": {
    "count": 1158,
    "method": "linear",
    "quantiles": {
      "0": 0.0,
      "0.25": 0.0,
      "0.5": 0.0,
      "0.75": 0.0,
      "0.9": 0.0,
      "0.95": 0.0,
      "0.99": 0.0,
      "1": 0.5199999999999818
    }
  },
  "cross_segment": {
    "count": 470,
    "method": "linear",
    "quantiles": {
      "0": 0.0,
      "0.25": 0.0,
      "0.5": 0.0,
      "0.75": 0.5400000000000205,
      "0.9": 0.9400000000000546,
      "0.95": 1.2019999999999793,
      "0.99": 3.4578000000000135,
      "1": 5.759999999999991
    }
  },
  "global_consecutive": {
    "count": 1628,
    "method": "linear",
    "quantiles": {
      "0": 0.0,
      "0.25": 0.0,
      "0.5": 0.0,
      "0.75": 0.0,
      "0.9": 0.0,
      "0.95": 0.7000000000000455,
      "0.99": 1.6345999999999916,
      "1": 5.759999999999991
    }
  }
}
```

RMS distribution and current/counterfactual bins:
```json
{
  "distribution": {
    "count": 1585,
    "method": "linear",
    "quantiles": {
      "0": 0.0011635940481095175,
      "0.01": 0.007394421019864664,
      "0.05": 0.015167376459589682,
      "0.1": 0.019491868422199507,
      "0.25": 0.03056025307316603,
      "0.5": 0.04354448548556751,
      "0.75": 0.05761100526973704,
      "0.9": 0.06938726919145753,
      "0.95": 0.0779284589002585,
      "0.99": 0.09200198163176719,
      "1": 0.12329573070605578
    }
  },
  "population": "all finite measured canonical RMS; missing values excluded",
  "equal_range": {
    "normalization": {
      "min_rms": 0.0011635940481095175,
      "max_rms": 0.12329573070605578,
      "valid_count": 1585,
      "font_weights": [
        300,
        500,
        700,
        900
      ],
      "strategy": "equal_range_bins",
      "bin_edges": [
        0.031696628212596084,
        0.06222966237708265,
        0.09276269654156921
      ],
      "boundary_rule": "internal boundary belongs to upper bin; clamp outside range",
      "missing_or_collapsed": 500
    },
    "exact_internal_boundaries": [
      0.031696628212596084,
      0.06222966237708265,
      0.09276269654156921
    ],
    "bin_intervals": [
      {
        "weight": 300,
        "lower_inclusive": 0.0011635940481095175,
        "upper_exclusive": 0.031696628212596084,
        "includes_maximum": false
      },
      {
        "weight": 500,
        "lower_inclusive": 0.031696628212596084,
        "upper_exclusive": 0.06222966237708265,
        "includes_maximum": false
      },
      {
        "weight": 700,
        "lower_inclusive": 0.06222966237708265,
        "upper_exclusive": 0.09276269654156921,
        "includes_maximum": false
      },
      {
        "weight": 900,
        "lower_inclusive": 0.09276269654156921,
        "upper_exclusive": 0.12329573070605578,
        "includes_maximum": true
      }
    ],
    "bins": [
      {
        "font_weight": 300,
        "count": 422,
        "percentage_all_entries": 25.905463474524247,
        "valid_rms_count": 422,
        "missing_rms_count": 0,
        "rms": {
          "count": 422,
          "method": "linear",
          "quantiles": {
            "0": 0.0011635940481095175,
            "0.5": 0.02267882944544756,
            "1": 0.03169239522666688
          }
        }
      },
      {
        "font_weight": 500,
        "count": 917,
        "percentage_all_entries": 56.29220380601596,
        "valid_rms_count": 873,
        "missing_rms_count": 44,
        "rms": {
          "count": 873,
          "method": "linear",
          "quantiles": {
            "0": 0.0317848766709765,
            "0.5": 0.04553982137474531,
            "1": 0.06222742203548272
          }
        }
      },
      {
        "font_weight": 700,
        "count": 275,
        "percentage_all_entries": 16.881522406384285,
        "valid_rms_count": 275,
        "missing_rms_count": 0,
        "rms": {
          "count": 275,
          "method": "linear",
          "quantiles": {
            "0": 0.06231748373293683,
            "0.5": 0.06987875967788572,
            "1": 0.09261574228139405
          }
        }
      },
      {
        "font_weight": 900,
        "count": 15,
        "percentage_all_entries": 0.9208103130755065,
        "valid_rms_count": 15,
        "missing_rms_count": 0,
        "rms": {
          "count": 15,
          "method": "linear",
          "quantiles": {
            "0": 0.09304983451287731,
            "0.5": 0.10401313766242881,
            "1": 0.12329573070605578
          }
        }
      }
    ]
  },
  "quantile_counterfactual": {
    "label": "DIAGNOSTIC COUNTERFACTUAL; never written to production visuals",
    "quartile_edges": [
      0.03056025307316603,
      0.04354448548556751,
      0.05761100526973704
    ],
    "measured_population": 1585,
    "counts": {
      "300": 396,
      "500": 396,
      "700": 396,
      "900": 397
    },
    "missing_rms_entries_not_assigned": 44,
    "ties": "exact boundaries enter upper bin; quartiles need not have identical counts"
  },
  "outlier_observation": {
    "tukey_upper_fence": 0.09818713356459355,
    "above_fence_count": 10,
    "maximum_above_fence": true,
    "interpretation": "A distributional high outlier is not proof of erroneous measurement. Listen to extremes; no bin change made."
  }
}
```

Sample counts:
```json
{
  "counts": {
    "extension": 61,
    "emphasis": 14,
    "pause_before": 1
  },
  "sample_counts": {
    "f0": 30,
    "rms": 20,
    "extension": 20,
    "emphasis": 14,
    "pause": 14,
    "near_threshold": 20,
    "visual": 10
  },
  "sampling": "deterministic rankings and spaced samples; not a random or representative research sample",
  "all_emphasis_included": true,
  "total_sampled_events": 128
}
```

Debug coverage and punctuation collisions:
```json
{
  "debug_clip_coverage": {
    "duration": 45.06000000000006,
    "total_entries": 91,
    "cues": {
      "extension": 2,
      "emphasis": 0,
      "pause_before": 0
    },
    "valid_f0": 39,
    "lowest_f0": 116.82515679398088,
    "highest_f0": 341.1017974699996,
    "low_f0_below_full_median": 20,
    "high_f0_above_full_median": 19,
    "font_weights": {
      "300": 31,
      "700": 18,
      "500": 41,
      "900": 1
    },
    "definition": "low/high mean below/above full median; exact endpoints are not required",
    "replaced": false,
    "experimental_stimulus": false
  },
  "punctuation_collisions": {
    "count": 1,
    "criteria": "terminal lexical punctuation with suffix cue, or linguistic punctuation at/near pause boundary",
    "events": [
      {
        "word_id": "word_0086_0003",
        "word": "중결승,",
        "previous_word": "본선,",
        "start": 261.12,
        "reasons": [
          "linguistic_punctuation_near_pause_marker"
        ],
        "visual": {
          "color": "#D4E9DC",
          "font_weight": 500,
          "extension_marker": null,
          "emphasis_marker": null,
          "pause_before_marker": "…"
        },
        "rendered_boundary_preview": "본선, … 중결승,",
        "transcript_changed": false
      }
    ]
  }
}
```

Recommendations (not implemented):
- **no action needed**: Null F0 maps to white; semantic and raw data remain separate.
- **validate manually**: Listen to all emphasis, representative extension, global gaps, and missing-F0/volume examples.
- **parameter/design issue for later milestone**: Cross-segment gap omission is documented behavior, not established corruption; assess pause semantics before proposing changes.
- **parameter/design issue for later milestone**: Equal-range versus quartile counts are diagnostic comparisons; no production bin or threshold change is justified by counts alone.
- **expected limitation of word-level prototype**: Word-average syllable duration, word-wise F0 frames, and segment fallbacks limit interpretation.

No objective production software bug established. Word-level approximation, timing fallbacks, and estimator limitations require manual review. No syllable alignment or automatic tuning was implemented.
