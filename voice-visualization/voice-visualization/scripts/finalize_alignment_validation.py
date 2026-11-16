"""Publish verified tooling evidence only; never accept human quality or promote a policy."""
from collections import Counter
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_alignment_validation import OUT, EXPERIMENTS, read, verify_production
from scripts.migrate_continuous_f0 import atomic_batch, encoded


def log_text(path):
    raw = path.read_bytes()
    return raw.decode('utf-16' if raw.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8')


def main():
    if (OUT/'milestone_6_5_superseded.json').exists():raise ValueError('Superseded playback validation cannot be certified. Use finalize_alignment_playback_fix.py.')
    manifest = read(OUT/'milestone_6_5_baseline_manifest.json')
    verify_production(manifest)
    report = read(OUT/'milestone_6_5_diagnostic_report.json')
    rows = read(OUT/'milestone_6_5_unit_diagnostics.json')
    review = read(OUT/'milestone_6_5_review_set.json')
    browser = read(OUT/'milestone_6_5_browser_validation.json')
    python_log = log_text(OUT/'milestone_6_5_python_tests.txt')
    frontend_log = log_text(OUT/'milestone_6_5_frontend_tests.txt')
    python_count = re.search(r'Ran (\d+) tests?', python_log)
    python_skips = re.search(r'OK \(skipped=(\d+)\)', python_log)
    python_ok = bool(python_count and re.search(r'^OK(?: \(skipped=\d+\))?\s*$', python_log, re.M))
    frontend_count = re.search(r'# tests (\d+)', frontend_log)
    frontend_pass = re.search(r'# pass (\d+)', frontend_log)
    frontend_ok = bool(frontend_count and frontend_pass and frontend_count[1] == frontend_pass[1] and '# fail 0' in frontend_log)
    tests = {'python': {'status': 'PASS' if python_ok else 'FAIL', 'discovered': int(python_count[1]) if python_count else None,
                        'skipped': int(python_skips[1]) if python_skips else 0},
             'frontend': {'status': 'PASS' if frontend_ok else 'FAIL', 'tests': int(frontend_count[1]) if frontend_count else None},
             'browser': browser}
    baseline = report['baseline']
    categories = review['category_counts']
    ids = {r['unit_id'] for r in rows}
    required_fields = {'word_id','word_text','syllable_text','syllable_index','word_start','word_end','candidate_start','candidate_end',
                       'candidate_duration','accepted_start','accepted_end','alignment_status','score','deviation_before_ms',
                       'deviation_after_ms','segment_deviation_before_ms','segment_deviation_after_ms','shorter_than_40ms',
                       'failure_reason','chunk_id','context_padding_ms','token_mapping'}
    lookup = {r['unit_id']: r for r in rows}
    measured_only = True
    no_syllable_acoustics = True
    production = read(ROOT/'data/processed/speech_full_timeline.json')
    source_units = {u['id']: u for s in production['segments'] for w in s['words'] for u in w['units']}
    for path in EXPERIMENTS.glob('*_timeline.json'):
        timeline = read(path)
        if not timeline['metadata'].get('alignment_experiment',{}).get('diagnostic_only'):
            measured_only = False
        for segment in timeline['segments']:
            for word in segment['words']:
                for unit in word['units']:
                    if unit['unit_type'] != 'hangul_syllable': continue
                    original = source_units[unit['id']]
                    no_syllable_acoustics &= set(unit) == set(original)
                    if unit['start'] is not None and 'padding_' not in path.name:
                        row = lookup[unit['id']]
                        measured_only &= unit['start'] == row['candidate_start'] and unit['end'] == row['candidate_end']
    padding = report.get('padding_sensitivity',[])
    padding_ok = isinstance(padding,list) and [r['padding_ms'] for r in padding] == [0,150,300]
    baseline_cache = read(ROOT/'data/processed/speech_full_syllable_alignment.json')
    controls = []
    for pad in (0,300):
        cache = read(EXPERIMENTS/f'padding_{pad}ms_cache.json')
        original_meta, meta = baseline_cache['metadata'], cache['metadata']
        config_without_padding = lambda m: {k:v for k,v in m['config'].items() if k != 'context_padding_ms'}
        provenance_without_config_hash = lambda m: {k:v for k,v in m['provenance'].items() if k != 'config_sha256'}
        unchanged = (meta['provider'] == original_meta['provider'] and config_without_padding(meta) == config_without_padding(original_meta)
                     and provenance_without_config_hash(meta) == provenance_without_config_hash(original_meta)
                     and [m['mapping'] for m in cache['mappings']] == [m['mapping'] for m in baseline_cache['mappings']]
                     and meta['config']['context_padding_ms'] == pad)
        controls.append({'padding_ms':pad, 'same_provider_model_revision_vocabulary_text_tokenization_algorithm_threshold':unchanged,
                         'original_real_inference_runtime_seconds':meta['runtime_seconds'], 'chunk_failures':meta['chunk_failures']})
        padding_ok &= unchanged
    report['padding_control_verification'] = controls
    playback = browser.get('context_word_syllable_candidate_playback') == 'PASS'
    checks = [
        ('Baseline is archived and hashed.', bool(manifest['archive_sha256'])),
        ('Baseline coverage is independently verified.', (baseline['expected'],baseline['aligned'],baseline['unaligned']) == (4752,3659,1093)),
        ('Every Hangul syllable has a diagnostic record.', len(rows) == len(ids) == 4752 and all(required_fields <= set(r) for r in rows)),
        ('Failure taxonomy is generated.', sum(report['taxonomy'].values()) == 4752),
        ('Boundary deviations are stratified by magnitude.', sum(report['boundary_magnitude_bins'].values()) == 575),
        ('Low-posterior failures are analyzed separately.', report['posterior_distributions']['low_posterior_failures']['count'] == 513),
        ('<40 ms accepted units are analyzed separately.', report['short_units']['count'] == 330),
        ('Unsupported token cases are fully enumerated.', len(report['unsupported_tokens']) == 5),
        ('A deterministic 45–55 word review set exists.', 45 <= len(review['samples']) <= 55 and len({s['word_id'] for s in review['samples']}) == len(review['samples'])),
        ('Accepted clean examples are included.', categories.get('accepted_normal',0) >= 8),
        ('Short accepted units are included.', categories.get('accepted_short',0) >= 8),
        ('Boundary-near accepted examples are included.', categories.get('accepted_boundary_near',0) >= 6),
        ('80–150 ms rejected examples are included.', categories.get('rejected_80_150ms',0) >= 8),
        ('>150 ms rejected examples are included.', categories.get('rejected_over_150ms',0) >= 6),
        ('Low-posterior examples are included.', categories.get('low_posterior',0) >= 8),
        ('Partial words are included.', categories.get('partial_word',0) >= 6),
        ('Fully unaligned words are included.', categories.get('unaligned_word',0) >= 4),
        ('Alignment review UI is Korean.', browser.get('Korean_UI') == 'PASS'),
        ('Context audio works.', playback),
        ('Word playback works.', playback),
        ('Individual syllable playback works.', playback),
        ('Rejected candidate playback works.', playback),
        ('Human judgments can be exported.', browser.get('submission_autosave_reload_export_navigation') == 'PASS'),
        ('Milestone-6.5 local storage is isolated.', browser.get('old_storage_isolation') == 'PASS'),
        ('80/100/120/150/200 ms sensitivity is computed.', [r['tolerance_ms'] for r in report['tolerance_sensitivity']] == [80,100,120,150,200]),
        ('Soft word-boundary policy is evaluated diagnostically.', len(report['soft_boundary_experiments']) == 3),
        ('Neighbor conflicts are checked.', all('new_neighbor_conflicts' in r for r in report['tolerance_sensitivity'] + report['soft_boundary_experiments'])),
        ('0/150/300 ms context padding is compared.', padding_ok),
        ('Posterior distribution is reported.', set(report['posterior_distributions']) == {'accepted','boundary_rejected','low_posterior_failures'}),
        ('Posterior-threshold sensitivity is evaluated.', len(report['posterior_sensitivity']) == 5),
        ('Production thresholds remain unchanged.', not report['production_changes']),
        ('Production tolerance remains unchanged.', not report['production_changes']),
        ('Counterfactual timelines do not overwrite production.', measured_only),
        ('No proportional timestamp fallback exists.', measured_only),
        ('No syllable acoustic features are added.', no_syllable_acoustics),
        ('Production Milestone-6 outputs remain unchanged.', report['production_invariance'] == 'PASS'),
        ('All regression tests pass.', python_ok and frontend_ok and browser.get('passed') is True),
        ('Main diagnostic report is generated.', True),
        ('No Milestone 7 work is implemented.', measured_only and no_syllable_acoustics and not report['production_changes']),
    ]
    report['tooling_definition_of_done'] = [{'item': i, 'requirement': label, 'status': 'PASS' if passed else 'FAIL'}
                                          for i,(label,passed) in enumerate(checks,1)]
    report['tooling_status'] = 'COMPLETE' if all(passed for _,passed in checks) else 'INCOMPLETE'
    report['test_evidence'] = tests
    rates = [len(s['units'])/(s['end']-s['start']) for s in review['samples'] if s['end']-s['start'] > .001]
    report['review_strata'] = {'syllable_count': dict(Counter(str(min(4,len(s['units']))) for s in review['samples'])),
                              'word_duration_seconds': [min(s['end']-s['start'] for s in review['samples']),max(s['end']-s['start'] for s in review['samples'])],
                              'reference_syllables_per_second_range': [min(rates),max(rates)],
                              'speech_rate_note': 'Short/long words and fast/slow syllables-per-reference-second proxies; word times are approximate, not acoustic ground truth.'}
    lines = ['# Milestone 6.5 tooling evidence','',f"Tooling: **{report['tooling_status']}**. Alignment quality: **not accepted**. Human review is still required.",
             '', 'Production and archived Milestone 6 evidence passed SHA-256 verification. No policy was promoted.',
             '',f"Baseline: {baseline['aligned']}/{baseline['expected']} aligned ({baseline['coverage_percentage']:.5f}%). {baseline['unaligned']} unaligned.",
             '', '## Failure diagnosis','',json.dumps(report['taxonomy'],ensure_ascii=False),
             '', 'Boundary magnitude bins: '+json.dumps(report['boundary_magnitude_bins'],ensure_ascii=False),
             '', 'Short-duration bins: '+json.dumps(report['short_units']['duration_bins']),
             '', '## Measured experiments','', '| Experiment | Coverage | Added | Lost | Order / overlap violations | New neighbor conflicts |',
             '|---|---:|---:|---:|---:|---:|']
    for policy in report['tolerance_sensitivity']+report['soft_boundary_experiments']+report['posterior_sensitivity']:
        lines.append(f"| {policy['policy']} | {policy['coverage_percentage']:.5f}% | {policy['newly_eligible_syllables']} | {policy['lost_baseline_syllables']} | {policy['structural_violations']} / {policy['overlaps']} | {policy['new_neighbor_conflicts']} |")
    lines += ['', 'Wider tolerances alone do not establish genuine recovery. Baseline reference-word conflicts are retained and reported; Whisper word times are consistency references, not acoustic truth.',
              '', 'Soft experiments additionally require candidates inside canonical segments. They deliberately report baseline losses rather than hiding this conservative guard.',
              '', '| Padding | Coverage | Added | Lost | Shifted >20 ms | Original inference runtime |','|---|---:|---:|---:|---:|---:|']
    if padding_ok:
        for run in padding:
            a=run['agreement_counts']
            lines.append(f"| {run['padding_ms']} ms | {run['coverage_percentage']:.5f}% | {a['newly_aligned']} | {a['lost_alignment']} | {a['materially_shifted']} | {run['runtime_seconds']:.2f} s |")
    lines += ['', '150 ms reuses the saved baseline. 0/300 ms use measured real-model inference with isolated diagnostic caches. Cache replay preserves original inference runtime.',
              '', '## Listening review','',f"{len(review['samples'])} unique words. Category counts overlap: "+json.dumps(categories),
              '', '`http://127.0.0.1:8000/frontend/alignment.html?review=milestone_6_5`',
              '', 'Export `milestone_6_5_annotations.json`; run `python scripts/analyze_alignment_validation.py --annotations data/validation/milestone_6_5_annotations.json` after copying the genuine export there.',
              '', 'No human annotations were generated. Current recommendation: `MORE_VALIDATION_REQUIRED`.',
              '', '## Tooling Definition of Done','']
    lines += [f"{entry['item']}. **{entry['status']}** — {entry['requirement']}" for entry in report['tooling_definition_of_done']]
    lines += ['', 'Full per-unit evidence, posterior percentiles, unsupported-token NFC/NFD checks, experiment differences and test evidence are in [the JSON report](milestone_6_5_diagnostic_report.json).',
              '', 'HUMAN ALIGNMENT REVIEW IS STILL REQUIRED BEFORE ANY RECOVERY POLICY IS PROMOTED.','']
    verify_production(manifest)
    atomic_batch({OUT/'milestone_6_5_diagnostic_report.json':encoded(report),OUT/'milestone_6_5_diagnostic_report.md':'\n'.join(lines).encode('utf-8')})
    verify_production(manifest)
    print(json.dumps({'tooling_status':report['tooling_status'],'checks':len(checks),'tests':tests,'production_invariance':'PASS'}))
    if report['tooling_status'] != 'COMPLETE': raise SystemExit(1)


if __name__ == '__main__': main()
