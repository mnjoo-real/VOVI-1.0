"""Fail-closed canonical, coordinate and sample-exact audio integrity validator."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.alignment_playback import validate_review
from scripts.prepare_alignment_validation import OUT, read, verify_production


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review-set',type=Path,default=OUT/'milestone_6_5r_review_set.json')
    args=parser.parse_args()
    verify_production(read(OUT/'milestone_6_5_baseline_manifest.json'))
    result=validate_review(read(args.review_set),read(ROOT/'data/processed/speech_full_timeline.json'),ROOT)
    print(json.dumps({'version':result['version'],'status':result['status'],'checked':result['checked'],'sample_exact_audio_check':result['sample_exact_audio_check']}))


if __name__=='__main__':main()
