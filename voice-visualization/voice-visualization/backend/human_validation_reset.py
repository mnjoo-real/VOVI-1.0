"""Staged Korean review schema; accepted 5.7 decision thresholds remain unchanged."""
from copy import deepcopy
from backend.human_validation import analyze_human, validate_annotations

VERSION = "milestone_5_7r"

def validate_reset(review, export):
    if review.get("review_version") != VERSION or export.get("review_version") != VERSION or export.get("workflow_version") != VERSION or export.get("UI_language") != "ko":
        raise ValueError("검증 버전이 일치하지 않습니다. 기존 5.7 응답은 새 검증에 사용할 수 없습니다.")
    if export.get("selected_unique") != len(review["events"]): raise ValueError("검증 항목 수가 일치하지 않습니다.")
    converted_review = deepcopy(review); converted_review["dataset_id"] = review["dataset_id"]
    for category in ("continuous_only_f0","f0_disagreement"):
        converted_review["questions"][category]["clearly_voiced"] = ["yes","no","unsure"]
    converted_export = deepcopy(export); converted_export["review_version"] = "5.7"
    lookup = {e["event_id"]:e for e in review["events"]}; originals = {}
    for annotation in converted_export.get("events",[]):
        event = lookup.get(annotation.get("event_id"))
        if not event: raise ValueError("알 수 없는 검증 항목입니다.")
        originals[annotation["event_id"]] = deepcopy(annotation)
        pitch = any(c in event["categories"] for c in ("continuous_only_f0","f0_disagreement"))
        stages = annotation.get("stages",{})
        if pitch:
            answer = annotation.get("judgments",{}).get("clearly_voiced")
            if answer is not None and answer not in ("clearly","partly","no","cannot_judge"): raise ValueError("유성 발화 응답이 올바르지 않습니다.")
            if answer is not None: annotation["judgments"]["clearly_voiced"] = "yes" if answer in ("clearly","partly") else "no" if answer == "no" else "unsure"
            for key in ("voicing_submitted","pitch_values_revealed"):
                if type(stages.get(key,False)) is not bool: raise ValueError("단계 정보가 올바르지 않습니다.")
            if stages.get("voicing_submitted") and answer is None: raise ValueError("1차 응답 없이 단계를 제출할 수 없습니다.")
            if stages.get("pitch_values_revealed") and not stages.get("voicing_submitted"): raise ValueError("1차 제출 전에 F0를 공개할 수 없습니다.")
            if any(k in annotation.get("judgments",{}) for k in ("f0_plausibility","estimate_preference")) and not stages.get("pitch_values_revealed"):
                raise ValueError("추정값 공개 전에 음높이 평가를 제출할 수 없습니다.")
            if annotation.get("submitted") and not (stages.get("voicing_submitted") and stages.get("pitch_values_revealed")):
                raise ValueError("F0 검증의 두 단계를 모두 완료해야 합니다.")
        usage = annotation.get("reference_tone_usage",[])
        if not isinstance(usage,list): raise ValueError("기준음 사용 정보가 올바르지 않습니다.")
        for tone in usage:
            name = tone.get("estimate"); frequency = tone.get("frequency_hz")
            expected = event.get("continuous_f0_hz") if name == "continuous" else event.get(event["estimate_order"][0 if name == "A" else 1]+"_f0_hz") if name in ("A","B") else None
            if expected is None or frequency != expected or not review["pitch_bounds"]["min"] <= frequency <= review["pitch_bounds"]["max"]:
                raise ValueError("기준음 주파수 또는 추정값 정보가 일치하지 않습니다.")
    validated = validate_annotations(converted_review,converted_export)
    return converted_review, converted_export, validated, originals

def analyze_reset(review, export=None):
    exclusions = []
    if export is None:
        result = analyze_human(review)
    else:
        adapted_review, adapted, validated, originals = validate_reset(review,export)
        completion = sum(a["complete"] for a in validated)
        # Uncertain voicing or contradictory no-voicing/plausible responses must
        # never inflate the primary acceptance denominator.
        for annotation in adapted["events"]:
            original = originals[annotation["event_id"]]
            voice = original["judgments"].get("clearly_voiced")
            plausibility = original["judgments"].get("f0_plausibility")
            if plausibility and (voice == "cannot_judge" or voice == "no" and plausibility != "clearly_implausible"):
                exclusions.append(annotation["event_id"])
                annotation["judgments"]["f0_plausibility"] = "cannot_judge"
        result = analyze_human(adapted_review,adapted)
        assert result["completed"] == completion
        filtered_counts = deepcopy(result["continuous_only"]["counts"])
        raw_counts = {option:sum("continuous_only_f0" in a["categories"] and a["judgments"].get("f0_plausibility") == option for a in originals.values())
                      for option in ("plausible","questionable","clearly_implausible","cannot_judge")}
        result["continuous_only"]["counts"] = raw_counts
        result["continuous_only"]["judgeability_filtered_counts"] = filtered_counts
        result["continuous_only"]["counts_note"] = "counts preserve actual responses; primary rates use stage-filtered judgeability and exclusions; no human answer is overwritten"
        result["annotations"] = [{**originals[a["event_id"]],"complete":a["complete"]} for a in validated]
        result["voiced_speech_stage_counts"] = {v:sum(a["judgments"].get("clearly_voiced") == v for a in originals.values()) for v in ("clearly","partly","no","cannot_judge")}
    result.update(review_version=VERSION, workflow_version=VERSION, UI_language="ko", judgeability_excluded_event_ids=exclusions,
                  staged_judgeability_rule="Voicing clear/partial plus post-reveal judgment; no-voicing + clearly implausible counts as rejection; uncertain or contradictory responses excluded from primary denominator; unanswered never positive")
    return result
