from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import yaml
from backend.alignment_validation import diagnostics, summarize, review_set, evaluate_policy, validate_annotations, analyze_review, percentile
from backend.syllable_alignment import file_hash
from scripts.prepare_alignment_validation import freeze_baseline, verify_production, unsupported_analysis, counterfactual

ROOT=Path(__file__).resolve().parents[1]
read=lambda p:json.loads((ROOT/p).read_text(encoding='utf-8'))


def candidate(deviation):
    return {'unit_id':'u','word_id':'w','word_text':'가','candidate_start':1-deviation/1000,'candidate_end':1.1,'score':.5,
            'word_start':1,'word_end':1.2,'candidate_duration':.1+deviation/1000,'alignment_status':'unaligned',
            'token_mapping':{'token_positions':[0]},'deviation_ms':deviation,'chunk_start':0,'chunk_end':3,
            'segment_start':0,'segment_end':3,'neighbor_conflicts':[]}


class AlignmentValidationTests(unittest.TestCase):
    def test_interval_survey_validation_and_summary(self):
        review=read('data/validation/milestone_6_5r_review_set.json');sample=review['samples'][0]
        units=[u for u in sample['units'] if u['candidate_start'] is not None and u['candidate_end']>u['candidate_start']]
        event={'word_id':sample['word_id'],'survey_version':'per_interval_v1','interval_judgments':{
            u['unit_id']:{'heard':'Synthetic test observation','severity':'clear'} for u in units},'submitted':True,'note':'Synthetic only'}
        annotations={'version':review['version'],'dataset_id':review['dataset_id'],'survey_version':'per_interval_v1','events':[event]}
        validate_annotations(review,annotations);result=analyze_review(review,annotations)
        self.assertEqual(result['completed'],1);self.assertEqual(result['severity_counts']['clear'],len(units))
        self.assertEqual(result['recommendation'],'MORE_VALIDATION_REQUIRED');self.assertFalse(result['production_changed'])
        broken=deepcopy(annotations);broken['events'][0]['interval_judgments'].pop(units[0]['unit_id'])
        with self.assertRaises(ValueError):validate_annotations(review,broken)
        broken=deepcopy(annotations);answer=broken['events'][0]['interval_judgments'][units[0]['unit_id']];answer['heard']=''
        with self.assertRaises(ValueError):validate_annotations(review,broken)
        answer['severity']='cannot_judge';validate_annotations(review,broken)
        broken['events'][0]['submitted']=False;answer['severity']=None;validate_annotations(review,broken)
        self.assertEqual(analyze_review(review,broken)['completed'],0)

    @classmethod
    def setUpClass(cls):
        cls.full=read('data/processed/speech_full_timeline.json');cls.cache=read('data/processed/speech_full_syllable_alignment.json')
        cls.config=yaml.safe_load((ROOT/'config/alignment_validation.yaml').read_text(encoding='utf-8'))
        cls.rows=diagnostics(cls.full,cls.cache,cls.config);cls.review=review_set(cls.full,cls.rows,cls.config)

    def annotations(self,count=1):
        return {'version':'milestone_6_5','dataset_id':self.review['dataset_id'],
                'events':[{'word_id':s['word_id'],'judgments':{k:next(iter(self.review['questions'][k]['options'])) for k in s['question_keys']},
                           'unit_judgments':{k:'plausible' for k in s['recovery_unit_ids']},'submitted':True,'note':'Synthetic unit test only; never saved as human evidence'} for s in self.review['samples'][:count]]}

    def test_verified_baseline_and_per_unit_complete(self):
        report=summarize(self.rows,self.config)
        self.assertEqual(len(self.rows),4752);self.assertEqual(len({r['unit_id'] for r in self.rows}),4752)
        self.assertEqual(report['baseline']['aligned'],3659)
        self.assertEqual(report['taxonomy']['boundary_deviation'],575);self.assertEqual(report['taxonomy']['low_posterior'],513)
        self.assertEqual(report['taxonomy']['unsupported_token'],5);self.assertEqual(report['short_units']['count'],330)
        self.assertEqual(sum(report['boundary_magnitude_bins'].values()),575)
        self.assertEqual(report['short_units']['duration_bins'],{'<20ms':0,'20-30ms':330,'30-40ms':0})

    def test_review_deterministic_quotas_reconstruction(self):
        self.assertEqual(self.review,review_set(self.full,self.rows,self.config))
        self.assertTrue(45<=len(self.review['samples'])<=55)
        self.assertEqual(len({s['word_id'] for s in self.review['samples']}),len(self.review['samples']))
        for key,n in self.config['review_quotas'].items():self.assertGreaterEqual(self.review['category_counts'].get(key,0),n)
        counts={min(4,s['units'][0]['word_syllable_count']) for s in self.review['samples']};self.assertEqual(counts,{1,2,3,4})

    def test_annotation_validation_incomplete_notes_cannot_judge(self):
        export=self.annotations();validate_annotations(self.review,export)
        answer=next(iter(export['events'][0]['judgments']));export['events'][0]['judgments'][answer]='cannot_judge'
        result=analyze_review(self.review,export);self.assertEqual(result['completed'],1);self.assertEqual(result['recommendation'],'MORE_VALIDATION_REQUIRED')
        self.assertIsNone(analyze_review(self.review)['accepted_broad_acceptable_rate'])
        broken=deepcopy(export);broken['events'][0]['judgments'][answer]='invalid'
        with self.assertRaises(ValueError):validate_annotations(self.review,broken)
        broken=deepcopy(export);broken['events'][0]['judgments']['fake']='yes'
        with self.assertRaises(ValueError):validate_annotations(self.review,broken)
        broken=deepcopy(export);broken['events'][0]['judgments'].pop(answer)
        with self.assertRaises(ValueError):validate_annotations(self.review,broken)
        broken['events'][0]['submitted']=False;validate_annotations(self.review,broken)
        broken=deepcopy(export);broken['version']='milestone_6'
        with self.assertRaises(ValueError):validate_annotations(self.review,broken)

    def test_tolerance_changes_only_when_structural_rules_pass(self):
        for dev,t,expected in [(70,80,1),(90,80,0),(90,100,1),(160,150,0),(160,200,1)]:
            self.assertEqual(evaluate_policy([candidate(dev)],tolerance_ms=t)['aligned_syllables'],expected)

    def test_extended_tolerance_neighbor_conflict_rejected(self):
        row=candidate(90);row['neighbor_conflicts']=[{'word_id':'previous','overlap_ms':20}]
        result=evaluate_policy([row],tolerance_ms=100)
        self.assertEqual(result['aligned_syllables'],0);self.assertEqual(result['rejection_counts']['neighbor_conflict'],1)

    def test_candidate_cannot_displace_next_baseline_unit(self):
        addition=candidate(90);addition['candidate_end']=1.19
        following=candidate(0);following.update(unit_id='following',candidate_start=1.15,candidate_end=1.2,alignment_status='aligned')
        policy=evaluate_policy([addition,following],tolerance_ms=100)
        self.assertEqual(policy['accepted_ids'],['following']);self.assertEqual(policy['overlaps'],0)

    def test_posterior_sensitivity_readonly(self):
        row=candidate(0);row['score']=.005;original=deepcopy(row)
        self.assertEqual(evaluate_policy([row],threshold=.01)['aligned_syllables'],0)
        self.assertEqual(evaluate_policy([row],threshold=.001)['aligned_syllables'],1);self.assertEqual(row,original)
        self.assertEqual(yaml.safe_load((ROOT/'config/alignment.yaml').read_text())['minimum_token_posterior'],.01)

    def test_soft_region_guard_and_no_synthetic_units(self):
        row=candidate(90);row['segment_start']=1
        self.assertEqual(evaluate_policy([row],tolerance_ms=100,soft=True)['aligned_syllables'],0)
        policy=evaluate_policy(self.rows,tolerance_ms=120);before=deepcopy(self.full);alternative=counterfactual(self.full,policy)
        self.assertEqual(self.full,before)
        lookup={r['unit_id']:r for r in self.rows}
        for s in alternative['segments']:
            for w in s['words']:
                for u in w['units']:
                    if u['unit_type']=='hangul_syllable' and u['start'] is not None:
                        self.assertEqual(u['start'],lookup[u['id']]['candidate_start']);self.assertEqual(u['end'],lookup[u['id']]['candidate_end'])

    def test_unsupported_all_five_actual_dictionary(self):
        cases=unsupported_analysis(self.rows,self.cache)
        self.assertEqual(len(cases),5);self.assertTrue(all(c['classification']=='true_model_vocabulary_limitation' for c in cases))

    def test_baseline_archive_and_production_readonly(self):
        manifest=read('data/validation/milestone_6_5_baseline_manifest.json');verify_production(manifest)
        before={p:file_hash(ROOT/p) for p in manifest['protected_sha256']}
        summarize(self.rows,self.config);review_set(self.full,self.rows,self.config)
        self.assertEqual(before,{p:file_hash(ROOT/p) for p in before})

    def test_padding_mock_isolated_from_production(self):
        from scripts.prepare_alignment_validation import run_padding
        baseline=deepcopy(self.full);manifest=read('data/validation/milestone_6_5_baseline_manifest.json')
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            with patch('scripts.prepare_alignment_validation.EXPERIMENTS',Path(folder)), patch('backend.syllable_alignment.KoreanCTCProvider') as provider, patch('scripts.prepare_alignment_validation.align_timeline',return_value=(deepcopy(self.full),deepcopy(self.cache))) as align:
                result=run_padding(self.full,self.cache,manifest,self.config)
                self.assertEqual([r['padding_ms'] for r in result],[0,150,300]);self.assertEqual(align.call_count,2)
                self.assertEqual([call.args[2].context_padding_ms for call in align.call_args_list],[0,300])
        self.assertEqual(self.full,baseline);verify_production(manifest)

    def test_pending_human_no_policy_promotion(self):
        report=summarize(self.rows,self.config);result=analyze_review(self.review,experiments=report)
        self.assertEqual(result['completed'],0);self.assertFalse(result['production_changed'])
        self.assertEqual(result['recommendation'],'MORE_VALIDATION_REQUIRED');self.assertIsNone(result['accepted_broad_acceptable_rate'])

    def test_secondary_boundary_reasons_preserved(self):
        row=next(r for r in self.rows if r['primary_class']=='boundary_deviation' and r['neighbor_conflicts'])
        self.assertIn('neighbor_conflict',row['boundary_subtypes_all']);self.assertGreater(len(row['boundary_subtypes_all']),1)

    def test_missing_path_and_mapping_explicit(self):
        data=deepcopy(self.full);unit=next(u for s in data['segments'] for w in s['words'] for u in w['units'] if u['unit_type']=='hangul_syllable')
        unit.update(start=None,end=None);unit['alignment'].update(status='unaligned',reason='chunk_alignment_failure',diagnostics={})
        row=diagnostics(data,self.cache,self.config)[0];self.assertEqual(row['primary_class'],'missing_path');self.assertIsNone(row['candidate_start'])
