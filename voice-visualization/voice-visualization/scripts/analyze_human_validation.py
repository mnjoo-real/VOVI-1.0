"""Summarize real exported researcher judgments; never migrate production."""
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.human_validation import analyze_human, results_markdown
from backend.human_validation_reset import analyze_reset, VERSION
from scripts.prepare_human_validation import read, sha

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-set",type=Path,default=ROOT/"data/validation/milestone_5_7r_review_set.json")
    parser.add_argument("--annotations",type=Path)
    args = parser.parse_args()
    try:
        review = read(args.review_set)
        corrected = review.get("review_version") == VERSION
        annotations_path = args.annotations or args.review_set.parent/("milestone_5_7r_annotations.json" if corrected else "milestone_5_7_annotations.json")
        if any(sha(ROOT/path) != expected for path,expected in review["protected_artifacts_sha256"].items()):
            raise ValueError("Production changed since preparation; prepare a fresh review set")
        export = read(annotations_path) if annotations_path.exists() else None
        result = analyze_reset(review,export) if corrected else analyze_human(review,export)
        result["annotations_file_present"] = export is not None
        output = args.review_set.parent
        stem = "milestone_5_7r_results" if corrected else "milestone_5_7_results"
        (output/(stem+".json")).write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        (output/(stem+".md")).write_text(results_markdown(result),encoding="utf-8")
        print(f"{result['status']}: {result['completed']}/{result['selected_unique']} ({result['completion_percentage']:.2f}%). {result['recommendation']}. Production unchanged.")
        return 0
    except (ValueError,KeyError,OSError) as error:
        print(f"Human validation analysis failed: {error}",file=sys.stderr); return 1

if __name__ == "__main__": sys.exit(main())
