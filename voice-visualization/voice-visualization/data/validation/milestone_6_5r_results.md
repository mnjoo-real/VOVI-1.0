# Milestone 6.5 alignment validation

Human alignment quality remains pending. Experiments are diagnostic only; production is unchanged.

```json
{
  "version": "milestone_6_5r",
  "dataset_id": "65107fe7b78ea0072126d7bad9e24f64e92dec30d9d21a2120585bac00b69b45",
  "completed": 0,
  "selected": 50,
  "completion_percentage": 0.0,
  "status": "HUMAN ALIGNMENT REVIEW NOT COMPLETED",
  "judgment_counts": {
    "accepted_quality": {},
    "short_quality": {},
    "boundary_quality": {},
    "low_posterior_quality": {},
    "partial_quality": {}
  },
  "accepted_broad_acceptable_rate": null,
  "boundary_quality_by_deviation": {},
  "low_posterior_judgments": [],
  "recovery_unit_judgments": {},
  "recommendation": "MORE_VALIDATION_REQUIRED",
  "policy_evidence": [
    {
      "policy": "soft_120ms_p0.01",
      "reviewed_newly_eligible_units": 0,
      "plausible_rate": null,
      "improvement_percentage_points": -2.125420875420886,
      "eligible_for_recommendation": false
    },
    {
      "policy": "soft_150ms_p0.01",
      "reviewed_newly_eligible_units": 0,
      "plausible_rate": null,
      "improvement_percentage_points": -2.125420875420886,
      "eligible_for_recommendation": false
    },
    {
      "policy": "soft_200ms_p0.01",
      "reviewed_newly_eligible_units": 0,
      "plausible_rate": null,
      "improvement_percentage_points": -2.125420875420886,
      "eligible_for_recommendation": false
    },
    {
      "policy": "baseline_80ms",
      "reviewed_newly_eligible_units": 0,
      "plausible_rate": null,
      "improvement_percentage_points": 0.0,
      "eligible_for_recommendation": false
    },
    {
      "policy": "hard_100ms_p0.01",
      "reviewed_newly_eligible_units": 0,
      "plausible_rate": null,
      "improvement_percentage_points": 0.06313131313130782,
      "eligible_for_recommendation": false
    },
    {
      "policy": "hard_120ms_p0.01",
      "reviewed_newly_eligible_units": 0,
      "plausible_rate": null,
      "improvement_percentage_points": 1.66245791245791,
      "eligible_for_recommendation": false
    },
    {
      "policy": "hard_150ms_p0.01",
      "reviewed_newly_eligible_units": 0,
      "plausible_rate": null,
      "improvement_percentage_points": 3.3880471380471278,
      "eligible_for_recommendation": false
    },
    {
      "policy": "hard_200ms_p0.01",
      "reviewed_newly_eligible_units": 0,
      "plausible_rate": null,
      "improvement_percentage_points": 3.3880471380471278,
      "eligible_for_recommendation": false
    },
    {
      "policy": "hard_80ms_p0.001",
      "reviewed_newly_eligible_units": 0,
      "plausible_rate": null,
      "improvement_percentage_points": 3.1144781144781035,
      "eligible_for_recommendation": false
    },
    {
      "policy": "hard_80ms_p0.005",
      "reviewed_newly_eligible_units": 0,
      "plausible_rate": null,
      "improvement_percentage_points": 1.0732323232323182,
      "eligible_for_recommendation": false
    },
    {
      "policy": "baseline_80ms",
      "reviewed_newly_eligible_units": 0,
      "plausible_rate": null,
      "improvement_percentage_points": 0.0,
      "eligible_for_recommendation": false
    },
    {
      "policy": "hard_80ms_p0.02",
      "reviewed_newly_eligible_units": 0,
      "plausible_rate": null,
      "improvement_percentage_points": -1.5572390572390589,
      "eligible_for_recommendation": false
    },
    {
      "policy": "hard_80ms_p0.05",
      "reviewed_newly_eligible_units": 0,
      "plausible_rate": null,
      "improvement_percentage_points": -3.1986531986532043,
      "eligible_for_recommendation": false
    }
  ],
  "decision_rules": {
    "minimum_completion": 0.9,
    "minimum_reviewed_recoverable_units": 5,
    "minimum_plausible_rate": 0.8,
    "maximum_accepted_quality_drop": 0.1,
    "minimum_improvement_percentage_points": 5,
    "maximum_new_neighbor_conflicts": 0,
    "maximum_monotonicity_violations": 0
  },
  "production_changed": false,
  "posterior_policy": {
    "current_threshold": 0.01,
    "recommendation": "MORE_VALIDATION_REQUIRED",
    "evidence": [
      {
        "threshold": 0.001,
        "reviewed_units": 0,
        "plausible_rate": null,
        "quality_supported": false
      },
      {
        "threshold": 0.005,
        "reviewed_units": 0,
        "plausible_rate": null,
        "quality_supported": false
      }
    ],
    "automatically_applied": false
  },
  "interpretation": "Engineering listening evidence; not scientific accuracy. Recommendation never writes production."
}
```
