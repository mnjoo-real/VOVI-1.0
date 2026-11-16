"""Synthetic validation fixtures stay in memory; no human responses are created."""
import copy
from collections import Counter
import hashlib
import json
from pathlib import Path
import unittest
from collect_audio_emoji_ratings import aggregate,validate_export
from prepare_audio_emoji_study import make_batches,ROOT,REPO


class AudioEmojiTests(unittest.TestCase):
    def fixture(self):
        study=dict(study_id='synthetic-test-only',condition='audio_only',emojis=[dict(id=str(i)) for i in range(8)],items=[dict(id='E001')])
        batches=[dict(id='B01',trials=[dict(trial_id='a',item_id='E001',is_repeat=False),
                                    dict(trial_id='b',item_id='E001',is_repeat=True,repeat_of='a')])]
        response=dict(trial_id='a',item_id='E001',status='rated',choice='none',ratings={str(i):0 for i in range(8)},reason=None,
                      play_count=1,ended_count=1,response_ms=1000)
        export=dict(schema_version=1,study_id=study['study_id'],condition='audio_only',rater_code='TEST-ONLY',group='dhh',
                    batch_id='B01',hearing_device='hearing_aid',consent=True,response_provenance='human_self_report',responses=[response])
        return study,batches,export

    def test_none_and_unevaluable_stay_distinct(self):
        s,b,e=self.fixture(); targets,rows,summary=aggregate([e],s,b)
        dhh=next(t for t in targets if t['group']=='dhh')
        self.assertEqual(dhh['none_rate'],1.)
        self.assertIsNone(dhh['emoji_conditional_distribution'])
        e['responses'][0].update(status='unevaluable',choice=None,ratings=None,reason='cannot_hear',play_count=0,ended_count=0)
        targets,_,_=aggregate([e],s,b); dhh=next(t for t in targets if t['group']=='dhh')
        self.assertEqual(dhh['n_unevaluable'],1)
        self.assertIsNone(dhh['none_rate'])
        self.assertIsNone(dhh['choice_distribution_with_none'])

    def test_repeat_is_not_a_second_rater_and_exports_are_idempotent(self):
        s,b,e=self.fixture(); r=copy.deepcopy(e['responses'][0]); r['trial_id']='b';e['responses'].append(r)
        targets,_,summary=aggregate([e,copy.deepcopy(e)],s,b)
        self.assertEqual(summary['primary_responses'],1)
        self.assertEqual(summary['repeat_responses'],1)
        self.assertEqual(summary['repeat_exact_choice_agreement'],1.)
        self.assertEqual(summary['duplicate_or_empty_exports'],1)

    def test_cross_group_identity_and_conflicts_are_rejected(self):
        s,b,e=self.fixture(); other=copy.deepcopy(e);other['group']='general'
        with self.assertRaises(ValueError):aggregate([e,other],s,b)
        other=copy.deepcopy(e);other['responses'][0]['response_ms']=2000
        with self.assertRaises(ValueError):aggregate([e,other],s,b)

    def test_invalid_ratings_or_unplayed_judgments_are_rejected(self):
        s,b,e=self.fixture()
        for change in [dict(ended_count=0),dict(ratings={'0':3}),dict(choice='neutral')]:
            bad=copy.deepcopy(e);bad['responses'][0].update(change)
            with self.assertRaises(ValueError):validate_export(bad,s,b)
        bad=copy.deepcopy(e);bad['responses'][0]['ratings']['0']=True
        with self.assertRaises(ValueError):validate_export(bad,s,b)

    def test_batch_coverage(self):
        batches=make_batches([f'E{i:03d}' for i in range(84)])
        self.assertEqual(len(batches),21)
        counts=Counter()
        for batch in batches:
            self.assertEqual(len(batch['trials']),22)
            main=[r for r in batch['trials'] if not r['is_repeat']]
            self.assertEqual(len({r['item_id'] for r in main}),20)
            counts.update(r['item_id'] for r in main)
        self.assertEqual(set(counts.values()),{5})

    def test_prepared_real_study_is_blind_train_only_and_audio_intact(self):
        root=ROOT/'results/audio-emoji-suitability-2026-10-15'
        private=[json.loads(line) for line in (root/'research_manifest.jsonl').read_text(encoding='utf-8').splitlines()]
        study=json.loads((root/'public/study.json').read_text(encoding='utf-8'))
        self.assertEqual(len(private),84)
        self.assertTrue(all(r['split']=='train' for r in private))
        self.assertEqual(len({r['audio_sha256'] for r in private}),84)
        self.assertEqual(set(Counter(r['majority_label'] for r in private if r['majority_label']).values()),{10})
        self.assertEqual(sum(r['majority_label'] is None for r in private),14)
        self.assertTrue(all(set(item)=={'id','audio'} for item in study['items']))
        self.assertTrue(all(set(t)=={'trial_id','item_id'} for b in study['batches'] for t in b['trials']))
        self.assertEqual(len(study['emojis']),8)
        for r in private:
            self.assertEqual(hashlib.sha256((root/'public/audio'/(r['item_id']+'.wav')).read_bytes()).hexdigest(),r['audio_sha256'])
        for e in study['emojis']:
            original=REPO/'frontend/assets/twemoji-14.0.2'/e['asset'].split('/')[-1]
            self.assertEqual((root/'public'/e['asset']).read_bytes(),original.read_bytes())


if __name__=='__main__':unittest.main()
