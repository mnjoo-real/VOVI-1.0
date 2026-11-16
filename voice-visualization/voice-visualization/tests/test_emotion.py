import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from backend.emotion import EmotionConfig,decision
from backend.live import LiveConfig,LiveSession
from tests.test_live import FakeModels,track

class EmotionTests(unittest.TestCase):
    def test_uncertain_hidden_and_confirmed_neutral_has_survey_emoji(self):
        config=EmotionConfig()
        self.assertIsNone(decision(dict(happy=.3,sad=.3,angry=.2,neutral=.2),config)['emoji'])
        neutral=decision(dict(happy=.02,sad=.02,angry=.01,neutral=.95),config)
        self.assertEqual(neutral['label'],'neutral')
        self.assertEqual(neutral['emoji'],'😐')
        self.assertEqual(decision(dict(happy=.8,sad=.1,angry=.05,neutral=.05),config)['emoji'],'😄')
    def test_invalid_probabilities_rejected(self):
        for scores in ({'happy':1},dict(happy=float('nan'),sad=0,angry=0,neutral=0),dict(happy=.9,sad=.9,angry=0,neutral=0)):
            with self.assertRaises(ValueError): decision(scores,EmotionConfig())
    def test_multimodal_only_on_final_uses_shared_transcript_and_pcm(self):
        models=FakeModels()
        calls=[]
        models.emotion=SimpleNamespace(analyze=lambda audio,text: calls.append((len(audio),text)) or dict(status='accepted',label='happy',emoji='😊'))
        session=LiveSession(models,LiveConfig(partial_interval_seconds=.5,emotion_enabled=True))
        with patch('backend.live.live_pitch',track):
            partial=session.feed(np.full(8000,.2,dtype='f4'),0)['events'][0]
            self.assertNotIn('emotion',partial)
            event=session.feed(np.full(3200,.2,dtype='f4'),1,True)['events'][0]
        self.assertEqual(calls,[(11200,event['text'])])
        self.assertEqual(models.calls,2)
        self.assertEqual(event['emotion']['label'],'happy')
        self.assertIn('emotion_ms',event['metrics'])
    def test_missing_or_failed_emotion_preserves_ahn(self):
        models=FakeModels()
        session=LiveSession(models,LiveConfig(emotion_enabled=True))
        with patch('backend.live.live_pitch',track):
            event=session.feed(np.full(8000,.2,dtype='f4'),0,True)['events'][0]
        self.assertEqual(event['emotion']['status'],'unavailable')
        self.assertTrue(event['words'][0]['display_units'])
        self.assertTrue(event['text'])

if __name__ == '__main__': unittest.main()
