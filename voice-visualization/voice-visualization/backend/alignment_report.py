"""Deterministic timing diagnostics and stratified listening inspection selection."""
from collections import Counter
from copy import deepcopy
import math


def syllable_group(n): return str(n) if n < 5 else '5+'


def duration_group(value):
    return '<0.20' if value < .2 else '0.20-0.30' if value < .3 else '0.30-0.50' if value < .5 else '0.50-1.00' if value < 1 else '>=1.00'


def alignment_report(timeline):
    config = timeline['metadata']['syllable_alignment']['config']
    tolerance = config['boundary_tolerance_ms']/1000; epsilon = config['overlap_epsilon_ms']/1000
    totals = Counter(); quality = Counter(); reasons = Counter(); examples = []; rows = []
    syllable_bins = {}; duration_bins = {}; global_previous = None; measured_durations = []
    for segment in timeline['segments']:
        for word in segment['words']:
            totals['canonical_words'] += 1
            units = [u for u in word['units'] if u['unit_type'] == 'hangul_syllable']
            n = len(units); aligned = [u for u in units if u['alignment']['status']=='aligned']
            lexical = [u for u in word['units'] if u['unit_type'] not in ('punctuation', 'separator')]
            category = 'pure_hangul_words' if n and len(lexical)==n else 'mixed_words' if n else 'non_hangul_words'
            totals[category] += 1
            if n:
                totals['expected_hangul_syllables'] += n; totals['aligned_hangul_syllables'] += len(aligned)
                state = 'fully_aligned_words' if len(aligned)==n else 'partially_aligned_words' if aligned else 'completely_unaligned_hangul_words'
                totals[state] += 1
                if word.get('timing_source', 'word') == 'word' and word['end'] > word['start']:
                    totals['valid_word_expected_syllables'] += n
                    totals['valid_word_aligned_syllables'] += len(aligned)
                for bins, key in ((syllable_bins,syllable_group(n)),(duration_bins,duration_group(word['end']-word['start']))):
                    entry = bins.setdefault(key, {'words':0,'expected_syllables':0,'aligned_syllables':0})
                    entry['words'] += 1; entry['expected_syllables'] += n; entry['aligned_syllables'] += len(aligned)
            else: state = 'non_hangul'
            previous = None; anomalies = []
            for unit in units:
                status = unit['alignment']['status']; diagnostics = unit['alignment'].get('diagnostics', {})
                if status != 'aligned':
                    reasons[unit['alignment']['reason']] += 1
                start = unit['start'] if status=='aligned' else diagnostics.get('candidate_start')
                end = unit['end'] if status=='aligned' else diagnostics.get('candidate_end')
                if start is None or end is None: continue
                candidate = status != 'aligned'; prefix = 'rejected_candidate_' if candidate else ''
                for name, condition in [('negative_duration',end<start), ('zero_duration',end==start),
                                        ('outside_word_exact',start<word['start']-1e-9 or end>word['end']+1e-9),
                                        ('outside_word_tolerance',start<word['start']-tolerance or end>word['end']+tolerance),
                                        ('outside_segment',start<segment['start']-1e-9 or end>segment['end']+1e-9)]:
                    if condition: quality[prefix+name] += 1; anomalies.append(name)
                if status == 'aligned':
                    measured_durations.append(end-start)
                    if previous is not None:
                        if start<previous[0]-epsilon: quality['within_word_monotonicity_violations'] += 1
                        if start<previous[1]-epsilon: quality['within_word_overlap_count'] += 1
                    if global_previous is not None:
                        if start<global_previous[0]-epsilon:
                            quality['monotonicity_violations'] += 1; anomalies.append('global_non_monotonic')
                        if start<global_previous[1]-epsilon:
                            quality['overlap_count'] += 1; anomalies.append('global_overlap')
                            if segment['id'] != global_previous[2]: quality['cross_segment_overlap_count'] += 1
                    global_previous = (start,end,segment['id'])
                    previous = (start,end)
            row = {'word_id':word['id'], 'segment_id':segment['id'], 'text':word['text'], 'start':word['start'], 'end':word['end'],
                   'category':category, 'state':state, 'expected_syllables':n, 'aligned_syllables':len(aligned),
                   'duration_group':duration_group(word['end']-word['start']), 'syllable_group':syllable_group(n),
                   'score':sum(u['alignment']['score'] for u in aligned)/len(aligned) if aligned else None,
                   'anomalies':sorted(set(anomalies)), 'units':deepcopy(word['units'])}
            rows.append(row)
            if n and (state != 'fully_aligned_words' or anomalies or category=='mixed_words'):
                examples.append(row)
    for key in ('pure_hangul_words','mixed_words','non_hangul_words','expected_hangul_syllables','aligned_hangul_syllables','fully_aligned_words','partially_aligned_words','completely_unaligned_hangul_words','valid_word_expected_syllables','valid_word_aligned_syllables'): totals.setdefault(key,0)
    totals['unaligned_hangul_syllables'] = totals['expected_hangul_syllables']-totals['aligned_hangul_syllables']
    totals['coverage_percentage'] = 100*totals['aligned_hangul_syllables']/totals['expected_hangul_syllables'] if totals['expected_hangul_syllables'] else 0
    totals['valid_word_coverage_percentage'] = 100*totals['valid_word_aligned_syllables']/totals['valid_word_expected_syllables'] if totals['valid_word_expected_syllables'] else 0
    for key in ('negative_duration','zero_duration','monotonicity_violations','overlap_count','within_word_monotonicity_violations','within_word_overlap_count','cross_segment_overlap_count','outside_word_exact','outside_word_tolerance','outside_segment'): quality.setdefault(key,0)
    denominator = totals['aligned_hangul_syllables']
    quality['exact_in_bound_percentage'] = 100*(denominator-quality['outside_word_exact'])/denominator if denominator else 0
    quality['tolerance_in_bound_percentage'] = 100*(denominator-quality['outside_word_tolerance'])/denominator if denominator else 0
    quality['out_of_bound_percentage'] = 100*quality['outside_word_tolerance']/denominator if denominator else 0
    if measured_durations:
        import numpy as np
        quality['unit_duration_quantiles_seconds'] = {str(q):float(np.quantile(measured_durations,q)) for q in (0,.1,.5,.9,1)}
        quality['units_shorter_than_40ms'] = sum(duration < .04-1e-9 for duration in measured_durations)
    for bins in (syllable_bins,duration_bins):
        for entry in bins.values(): entry['coverage_percentage']=100*entry['aligned_syllables']/entry['expected_syllables']
    selected = []; seen = set()
    def take(candidates,count):
        for row in candidates:
            if row['word_id'] not in seen:
                selected.append(deepcopy(row)); seen.add(row['word_id']); count -= 1
                if count <= 0: break
    hangul = [r for r in rows if r['expected_syllables']]
    for group in ('1','2','3','4','5+'):
        take([r for r in hangul if r['syllable_group']==group],4)
    take([r for r in hangul if r['state']=='partially_aligned_words'],4)
    take([r for r in hangul if r['state']=='completely_unaligned_hangul_words'],2)
    take(sorted(hangul,key=lambda r:r['end']-r['start']),3)
    take(sorted(hangul,key=lambda r:r['end']-r['start'],reverse=True),3)
    take(sorted((r for r in hangul if r['score'] is not None),key=lambda r:r['score']),3)
    take([r for r in hangul if r['anomalies']],3)
    take([r for r in hangul if r['category']=='mixed_words'],2)
    take(hangul,max(0,36-len(selected))) if len(selected)<36 else None
    selected=selected[:40]
    for row in selected:
        row['context_start']=max(0,row['start']-.6); row['context_end']=min(timeline['audio']['duration'],row['end']+.6)
    report={'milestone':6, 'totals':dict(totals), 'timing_quality':dict(quality), 'coverage_by_syllable_count':syllable_bins,
            'coverage_by_duration':duration_bins, 'failure_categories':dict(reasons), 'aligner':timeline['metadata']['syllable_alignment'],
            'engineering_target_percentage':95, 'target_met':totals['valid_word_coverage_percentage']>=95,
            'word_category_policy':'Pure-Hangul lexical content excludes punctuation/whitespace; fully aligned refers only to written Hangul blocks, not mixed-token spoken syllables.',
            'warnings':[], 'manual_validation':{'completed':False,'judgments':0,'inspection_words':len(selected)},
            'scope':'syllable timestamps only; existing word acoustics/detection/visualization unchanged'}
    if not report['target_met']:report['warnings'].append('Valid-word coverage below the 95% project engineering target; no timing fallback was used.')
    if totals['partially_aligned_words']:report['warnings'].append(f"{totals['partially_aligned_words']} partially aligned words require inspection.")
    if quality['outside_word_exact'] or quality['outside_segment']:report['warnings'].append('Boundary deviations exist and are reported; canonical boundaries were not rewritten.')
    if quality['monotonicity_violations'] or quality['overlap_count']:report['warnings'].append('Structural timing violations across canonical units exist; inspect the reported examples before treating boundaries as reliable.')
    if quality.get('units_shorter_than_40ms',0):report['warnings'].append('Some CTC path intervals remain shorter than 40 ms, especially final targets. Model path extents are approximate; manual boundary inspection is essential and no phonetic accuracy is claimed from coverage alone.')
    return report, examples, selected
