"""Runtime decisions; synthetic scores are not human emoji-suitability evidence."""
import unittest
from backend.embedding_ser import LABELS,ser_decision
from backend.emotion import EmotionConfig
from backend.emoji_structure import SER_POLICY


class EmbeddingSERTests(unittest.TestCase):
    def test_seven_user_selected_mappings(self):
        expected=dict(happiness='smiling_eyes',sadness='pensive',angry='angry',neutral='neutral',fear='screaming',surprise='open_mouth',disgust='steam')
        for label,eid in expected.items():
            scores={k:.01 for k in LABELS}; scores[label]=.94
            result=ser_decision(scores,EmotionConfig())
            self.assertEqual(result['emoji_id'],eid)
            self.assertEqual(result['emoji'],SER_POLICY['items'][eid]['glyph'])
            self.assertEqual(result['label'],label)
            self.assertFalse(result['human_suitability_validated'])

    def test_no_probability_renormalization_or_forced_neutral(self):
        scores=dict(happiness=.1,angry=.1,disgust=.5,fear=.05,neutral=.05,sadness=.1,surprise=.1)
        result=ser_decision(scores,EmotionConfig())
        self.assertEqual(result['status'],'uncertain')
        self.assertEqual(result['candidate_label'],'disgust')
        self.assertEqual(result['scores'],scores)
        self.assertIsNone(result['emoji_id'])

    def test_exact_score_contract(self):
        for scores in ({'happy':1.},{k:float('nan') for k in LABELS},{k:1. for k in LABELS}):
            with self.assertRaises(ValueError):ser_decision(scores,EmotionConfig())


if __name__=='__main__':unittest.main()
