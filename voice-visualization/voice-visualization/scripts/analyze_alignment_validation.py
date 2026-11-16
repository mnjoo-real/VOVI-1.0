"""Analyze genuine Milestone 6.5 exports; never write production or invent judgments."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.alignment_validation import analyze_review
from scripts.prepare_alignment_validation import read, markdown, verify_production, OUT
from scripts.migrate_continuous_f0 import atomic_batch, encoded


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review-set',type=Path,default=OUT/'milestone_6_5r_review_set.json')
    parser.add_argument('--annotations',type=Path)
    parser.add_argument('--experiments',type=Path,default=OUT/'milestone_6_5_diagnostic_report.json')
    args=parser.parse_args();manifest=read(OUT/'milestone_6_5_baseline_manifest.json');verify_production(manifest)
    review=read(args.review_set)
    from backend.alignment_playback import validate_review
    validate_review(review,read(ROOT/'data/processed/speech_full_timeline.json'),ROOT)
    result=analyze_review(review,read(args.annotations) if args.annotations else None,read(args.experiments))
    if result.get('survey_version')=='per_interval_v1':
        import json
        report='# Milestone 6.5R per-interval listening review\n\n'+result['status']+'\n\n```json\n'+json.dumps(result,ensure_ascii=False,indent=2)+'\n```\n'
        atomic_batch({OUT/'milestone_6_5r_interval_results.json':encoded(result),OUT/'milestone_6_5r_interval_results.md':report.encode('utf-8')})
    else:
        atomic_batch({OUT/'milestone_6_5r_results.json':encoded(result),OUT/'milestone_6_5r_results.md':markdown(result)})
    verify_production(manifest);print(result['status']+'; '+result['recommendation'])


if __name__=='__main__':main()
