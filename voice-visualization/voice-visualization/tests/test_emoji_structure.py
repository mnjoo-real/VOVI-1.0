import json
from pathlib import Path
import unittest
from backend.emoji_structure import ITEMS,attach_presentation,eight_role_decision
from backend.emotion import EmotionConfig,decision


class FinalStructureTests(unittest.TestCase):
    def test_confirmed_tiers_preserve_observed_coordinates(self):
        from backend.emoji_structure import STRUCTURE
        self.assertEqual([len(t['emoji_ids']) for t in STRUCTURE['arousal_tiers']], [3,2,3])
        self.assertEqual(set(ITEMS), {'crying','neutral','relieved','anxious_sweat',
                                    'grinning_smiling_eyes','angry','open_mouth','heart_eyes'})
        self.assertEqual(ITEMS['neutral']['neutral_relative']['delta_a'],0.)
        self.assertAlmostEqual(ITEMS['open_mouth']['neutral_relative']['delta_a'],.389,places=3)
        for tier in STRUCTURE['arousal_tiers']:
            self.assertNotIn('arousal',tier)
            for eid in tier['emoji_ids']:
                self.assertNotIn('design_coordinates',ITEMS[eid])
        self.assertIsNone(STRUCTURE['classification_thresholds'])

    def test_superseded_role_contract_is_suppressed(self):
        result=attach_presentation(dict(status='accepted',label_space='vovi-six-roles',label='angry'))
        self.assertIsNone(result['emoji_id'])

    def test_all_eight_roles_use_confirmed_assets_with_genuine_score_contract(self):
        for eid,item in ITEMS.items():
            scores = {k:.01 for k in ITEMS}; scores[eid]=.93
            result=eight_role_decision(scores,EmotionConfig(),provider='synthetic-contract-test')
            self.assertEqual(result['emoji'],item['glyph'])
            self.assertEqual(result['emoji_id'],eid)
            self.assertFalse(result['emoji_selection']['survey_coordinates_used_for_classification'])
            self.assertTrue((Path(__file__).resolve().parents[1]/'frontend'/result['emoji_selection']['asset']).is_file())

    def test_four_class_softmax_confidence_does_not_invent_positive_subroles(self):
        for score in (.7,.99):
            result=decision(dict(happy=score,sad=(1-score)/3,angry=(1-score)/3,neutral=(1-score)/3),EmotionConfig())
            self.assertEqual(result['emoji_id'],'grinning_smiling_eyes')
            self.assertNotIn('valence',result)
        for status in ('uncertain','unavailable'):
            self.assertIsNone(attach_presentation(dict(status=status,label='neutral'))['emoji'])

    def test_missing_provenance_wrong_ids_and_nonfinite_scores_rejected(self):
        valid = {k:1/len(ITEMS) for k in ITEMS}
        for scores,provider in ((valid,''),({'happy':1},'test'),({**valid,'neutral':float('nan')},'test')):
            with self.assertRaises(ValueError): eight_role_decision(scores,EmotionConfig(),provider=provider)


if __name__ == '__main__': unittest.main()
