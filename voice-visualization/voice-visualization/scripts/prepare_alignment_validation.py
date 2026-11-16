"""Prepare Milestone 6.5 validation only; production is hash-protected and never written."""
import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import sys
import unicodedata
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.syllable_alignment import AlignmentConfig, align_timeline, file_hash, digest
from backend.alignment_report import alignment_report
from backend.alignment_validation import diagnostics, summarize, review_set, analyze_review
from scripts.migrate_continuous_f0 import atomic_batch, encoded
OUT=ROOT/'data/validation'
EXPERIMENTS=OUT/'milestone_6_5_experiments'
BASELINE=OUT/'milestone_6_5_baseline'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def freeze_baseline():
    manifest_path=OUT/'milestone_6_5_baseline_manifest.json'
    if manifest_path.exists():
        manifest=read(manifest_path);verify_production(manifest);return manifest
    protected=list((ROOT/'data/processed').glob('speech_*'))+list((ROOT/'config').glob('*.yaml'))
    protected += list(OUT.glob('milestone_6_*'))+[ROOT/'data/audio/speech_full.wav',ROOT/'data/audio/speech_debug.wav',ROOT/'frontend/app.js']
    protected=[p for p in protected if p.is_file()]
    hashes={p.relative_to(ROOT).as_posix():file_hash(p) for p in sorted(set(protected))}
    archive_paths=['data/processed/speech_full_timeline.json','data/processed/speech_debug_timeline.json',
                   'data/processed/speech_full_syllable_alignment.json','config/alignment.yaml',
                   'data/validation/milestone_6_alignment_report.json','data/validation/milestone_6_alignment_failures.json']
    manifest={'version':'milestone_6_5','protected_sha256':hashes,'archive':'data/validation/milestone_6_5_baseline',
              'archive_sha256':{p:hashes[p] for p in archive_paths},'production_change_authorized':False}
    atomic_batch({**{BASELINE/p:(ROOT/p).read_bytes() for p in archive_paths},manifest_path:encoded(manifest)})
    return manifest


def verify_production(manifest):
    for path,expected in manifest['protected_sha256'].items():
        if file_hash(ROOT/path)!=expected:raise ValueError('Milestone 6 production/evidence changed: '+path)
    for path,expected in manifest['archive_sha256'].items():
        if file_hash(BASELINE/path)!=expected:raise ValueError('Frozen baseline archive changed: '+path)


def unsupported_analysis(rows, cache):
    from transformers import Wav2Vec2CTCTokenizer
    # Include tokenizer-added special tokens, exactly as the production provider.
    tokenizer=Wav2Vec2CTCTokenizer.from_pretrained(cache['metadata']['provider']['model'],revision=cache['metadata']['provider']['revision'],local_files_only=True)
    vocab=tokenizer.get_vocab()
    if digest(vocab)!=cache['metadata']['provider']['vocabulary_sha256']:raise ValueError('Pinned vocabulary identity mismatch')
    findings=[]
    for r in rows:
        if r['primary_class']!='unsupported_token':continue
        char=r['syllable_text'];nfc=unicodedata.normalize('NFC',char);nfd=unicodedata.normalize('NFD',char)
        direct=nfc in vocab;jamo=all(c in vocab for c in nfd)
        findings.append({'unit_id':r['unit_id'],'word_id':r['word_id'],'word_text':r['word_text'],'character':char,
                         'codepoint':f'U+{ord(char):04X}','NFC':nfc,'NFD':nfd,'direct_token_present':direct,
                         'jamo_tokens':[{ 'text':c,'codepoint':f'U+{ord(c):04X}','present':c in vocab} for c in nfd],
                         'classification':'objective_mapping_bug' if direct or jamo else 'true_model_vocabulary_limitation',
                         'reason':'No direct Hangul token and no complete NFD Jamo representation' if not direct and not jamo else 'Supported token incorrectly omitted'})
    return findings


def counterfactual(full, policy):
    result=deepcopy(full);accepted=set(policy['accepted_ids'])
    result['audio']['src']='../../audio/speech_full.wav'
    for segment in result['segments']:
        for word in segment['words']:
            for unit in word['units']:
                if unit['unit_type']!='hangul_syllable':continue
                details=unit['alignment'].get('diagnostics',{})
                if unit['id'] in accepted:
                    unit['start']=details.get('candidate_start',unit['start']);unit['end']=details.get('candidate_end',unit['end'])
                    unit['alignment']['status']='aligned';unit['alignment']['score']=details.get('candidate_score',unit['alignment']['score'])
                else:unit.update(start=None,end=None);unit['alignment'].update(status='unaligned',score=None)
                unit['alignment']['baseline_reason']=unit['alignment'].get('reason')
                unit['alignment']['reason']=None if unit['id'] in accepted else 'not_eligible_under_diagnostic_policy'
                unit['alignment']['diagnostic_policy']=policy['policy']
    result['metadata']['alignment_experiment']={'policy':policy['policy'],'diagnostic_only':True,'production_promotion':False}
    return result


def padding_comparison(baseline, other, padding):
    report,_,_=alignment_report(other)
    lookup=lambda data:{u['id']:u for s in data['segments'] for w in s['words'] for u in w['units'] if u['unit_type']=='hangul_syllable'}
    a,b=lookup(baseline),lookup(other);counts={'same_aligned_timestamp':0,'newly_aligned':0,'lost_alignment':0,'materially_shifted':0,'both_unaligned':0}
    details=[]
    for identifier,u in a.items():
        v=b[identifier];aa=u['start'] is not None;bb=v['start'] is not None
        if aa and bb:key='same_aligned_timestamp' if max(abs(u['start']-v['start']),abs(u['end']-v['end']))<=.02+1e-9 else 'materially_shifted'
        else:key='newly_aligned' if bb else 'lost_alignment' if aa else 'both_unaligned'
        counts[key]+=1
        if key in ('newly_aligned','lost_alignment','materially_shifted'):details.append({'unit_id':identifier,'category':key,'baseline_start':u['start'],'baseline_end':u['end'],'experimental_start':v['start'],'experimental_end':v['end']})
    return {'padding_ms':padding,'coverage_percentage':report['totals']['coverage_percentage'],'aligned_syllables':report['totals']['aligned_hangul_syllables'],
            'boundary_deviations':report['failure_categories'].get('outside_word_tolerance',0),'low_posterior':report['failure_categories'].get('low_target_posterior',0),
            'unsupported_tokens':report['failure_categories'].get('unsupported_dictionary',0),'timing_quality':report['timing_quality'],
            'runtime_seconds':other['metadata']['syllable_alignment']['runtime_seconds'],'agreement_epsilon_ms':20,'agreement_counts':counts,'unit_differences':details,
            'cache_reused':other['metadata']['syllable_alignment'].get('cache_reused',False),'diagnostic_only':True}


def run_padding(full, baseline_cache, manifest, config):
    from backend.syllable_alignment import KoreanCTCProvider
    baseline_config=AlignmentConfig.load();provider=None;comparisons=[]
    for padding in config['padding_ms']:
        if padding==150:
            result=full;cache=baseline_cache
        else:
            path=EXPERIMENTS/f'padding_{padding}ms_cache.json'
            # A valid existing diagnostic cache is reusable without a model load.
            if not path.exists():provider=provider or KoreanCTCProvider(baseline_config,allow_download=False)
            result,cache=align_timeline(full,ROOT/'data/audio/speech_full.wav',replace(baseline_config,context_padding_ms=padding),provider=provider,cache_path=path)
            verify_production(manifest)
            result['audio']['src']='../../audio/speech_full.wav'
            result['metadata']['alignment_experiment']={'padding_ms':padding,'diagnostic_only':True,'production_promotion':False}
            atomic_batch({path:encoded(cache),EXPERIMENTS/f'padding_{padding}ms_timeline.json':encoded(result)})
        comparisons.append(padding_comparison(full,result,padding))
        atomic_batch({EXPERIMENTS/'padding_comparison.json':encoded({'constant_model_transcript_tokenization_algorithm_threshold':True,'runs':comparisons})})
        print(f'Diagnostic padding {padding} ms: {comparisons[-1]["coverage_percentage"]:.3f}%',flush=True)
    return comparisons


def main():
    if (OUT/'milestone_6_5_superseded.json').exists():raise ValueError('Milestone 6.5 human review is superseded. Use prepare_alignment_playback_fix.py; old review evidence must not be regenerated or reused.')
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-padding-experiments',action='store_true');args=parser.parse_args()
    manifest=freeze_baseline();config=yaml.safe_load((ROOT/'config/alignment_validation.yaml').read_text(encoding='utf-8'))
    full=read(ROOT/'data/processed/speech_full_timeline.json');cache=read(ROOT/'data/processed/speech_full_syllable_alignment.json')
    rows=diagnostics(full,cache,config);report=summarize(rows,config);unsupported=unsupported_analysis(rows,cache)
    if any(r['classification']=='objective_mapping_bug' for r in unsupported):raise ValueError('Objective mapping bug found: fix with a regression before preparing validation')
    verified=report['baseline']
    if (verified['expected'],verified['aligned'],verified['unaligned'],report['taxonomy'].get('boundary_deviation'),report['taxonomy'].get('low_posterior'),report['taxonomy'].get('unsupported_token'),report['short_units']['count'])!=(4752,3659,1093,575,513,5,330):raise ValueError('Saved baseline differs from authorized Milestone 6: inspect before experimentation')
    review=review_set(full,rows,config)
    report.update(version='milestone_6_5',baseline_manifest='milestone_6_5_baseline_manifest.json',unsupported_tokens=unsupported,
                  objective_bugs_found=[],production_changes=[],production_invariance='PASS',
                  manual_review={'completed':False,'responses':0,'unique_words':len(review['samples']),'category_counts':review['category_counts']},
                  recommended_next_step='Complete Korean listening review; no recovery policy is justified yet.',
                  decision_rules=config['decision'],quality_acceptance='pending',recommendation='MORE_VALIDATION_REQUIRED')
    if args.run_padding_experiments:report['padding_sensitivity']=run_padding(full,cache,manifest,config)
    elif (EXPERIMENTS/'padding_comparison.json').exists():report['padding_sensitivity']=read(EXPERIMENTS/'padding_comparison.json')['runs']
    else:report['padding_sensitivity']={'status':'PENDING explicit real-model experiment command'}
    annotation_path=OUT/'milestone_6_5_annotations.json'
    results=analyze_review(review,read(annotation_path) if annotation_path.exists() else None,experiments=report)
    payloads={OUT/'milestone_6_5_unit_diagnostics.json':encoded(rows),OUT/'milestone_6_5_review_set.json':encoded(review),
              OUT/'milestone_6_5_diagnostic_report.json':encoded(report),OUT/'milestone_6_5_diagnostic_report.md':markdown(report),
              OUT/'milestone_6_5_results.json':encoded(results),OUT/'milestone_6_5_results.md':markdown(results)}
    for policy in report['tolerance_sensitivity']+report['soft_boundary_experiments']:
        payloads[EXPERIMENTS/(policy['policy']+'_timeline.json')]=encoded(counterfactual(full,policy))
    verify_production(manifest);atomic_batch(payloads);verify_production(manifest)
    print(json.dumps({'baseline':verified,'taxonomy':report['taxonomy'],'review_words':len(review['samples']),'production_unchanged':True},ensure_ascii=True),flush=True)


def markdown(report):
    return ('# Milestone 6.5 alignment validation\n\nHuman alignment quality remains pending. Experiments are diagnostic only; production is unchanged.\n\n```json\n'+json.dumps(report,ensure_ascii=False,indent=2)+'\n```\n').encode('utf-8')


if __name__=='__main__':main()
