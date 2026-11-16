import unittest
import json
from dataclasses import replace
from unittest.mock import patch
import numpy as np

from backend.asr import STTConfig, ASRResult, ASRSegment, ASRWord
from backend.continuous_pitch import PitchTrack
from backend.live import LiveConfig, LiveSession, OnlineStyles, live_pitch, RATE


def track(samples, rate=None, config=None):
    rate = RATE if rate is None or not isinstance(rate, int) else rate
    times = np.arange(.03, len(samples)/rate, .01)
    return PitchTrack(times, np.full(len(times), 160.), np.ones(len(times)),
        np.ones(len(times), dtype=bool), np.full(len(times), .2), {})


class FakeModels:
    stt = STTConfig()
    def __init__(self):
        self.calls = 0
    def transcribe(self, samples):
        self.calls += 1
        duration = len(samples)/RATE
        text = '가나다' if self.calls == 1 else '가나다라'
        return ASRResult('ko', 1, duration, [ASRSegment(text, 0, duration,
            [ASRWord(text, 0, duration)])])
    def align(self, timeline, samples):
        return timeline, 'test fallback'


class LiveTests(unittest.TestCase):
    def test_partial_revision_replaced_final_once_sample_clock_and_flush(self):
        session = LiveSession(FakeModels(), LiveConfig(partial_interval_seconds=.5))
        with patch('backend.live.live_pitch', track):
            quiet = session.feed(np.zeros(8000, dtype='f4'), 0)
            self.assertEqual(quiet['events'], [])
            partial = session.feed(np.full(8000, .2, dtype='f4'), 1)['events'][0]
            final = session.feed(np.full(3200, .2, dtype='f4'), 2, True)['events'][0]
        self.assertFalse(partial['final'])
        self.assertTrue(final['final'])
        self.assertEqual(partial['id'], final['id'])
        self.assertEqual(final['revision'], 2)
        self.assertEqual(final['start'], .5)
        self.assertEqual(final['words'][0]['start'], .5)
        self.assertEqual(final['text'], '가나다라')
        self.assertEqual(final['words'][0]['granularity'], 'word_fallback')
        self.assertTrue(session.closed)
        with self.assertRaises(ValueError): session.feed([], 3)

    def test_sequence_invalid_audio_do_not_mutate_state(self):
        session = LiveSession(FakeModels(), LiveConfig())
        for audio, sequence in [([.2], 1), ([float('nan')], 0), ([1e6], 0), (np.zeros(16001), 0)]:
            with self.assertRaises(ValueError): session.feed(audio, sequence)
        self.assertEqual(session.sequence, 0)
        self.assertEqual(session.received, 0)

    def test_hard_cap_and_silence_commit_without_lost_tail(self):
        session = LiveSession(FakeModels(), LiveConfig(partial_interval_seconds=.5, max_utterance_seconds=.5))
        with patch('backend.live.live_pitch', track):
            result = session.feed(np.full(10000, .2, dtype='f4'), 0)
            end = session.feed(np.empty(0), 1, True)
        self.assertTrue(result['events'][0]['final'])
        self.assertAlmostEqual(result['events'][0]['end'], .5)
        self.assertAlmostEqual(end['events'][0]['start'], .5)
        self.assertAlmostEqual(end['events'][0]['end'], .625)
        self.assertEqual(session.received, 10000)

    def test_silence_boundary_inter_word_gap(self):
        session = LiveSession(FakeModels(), LiveConfig(silence_seconds=.2))
        with patch('backend.live.live_pitch', track):
            session.feed(np.full(4000, .2, dtype='f4'), 0)
            first = session.feed(np.zeros(8000, dtype='f4'), 1)['events'][0]
            session.feed(np.full(4000, .2, dtype='f4'), 2)
            second = session.feed(np.empty(0), 3, True)['events'][0]
        self.assertNotEqual(first['id'], second['id'])
        self.assertAlmostEqual(second['words'][0]['gap_before'], .3)

    def test_true_syllable_features_and_conservative_partial_fallback(self):
        samples = np.full(16000, .2, dtype='f4')
        words = [dict(text='가나!', start=0., end=.6, gap_before=0., units=[
            dict(text='가', unit_type='hangul_syllable', start=0., end=.2, alignment={'status':'aligned'}),
            dict(text='나', unit_type='hangul_syllable', start=.2, end=.6, alignment={'status':'aligned'}),
            dict(text='!', unit_type='punctuation', start=None, end=None, alignment={'status':'non_alignable'})])]
        styles = OnlineStyles(LiveConfig(warmup_units=1, history_units=2))
        stats = styles.map(words, samples, track(samples, RATE, None))
        self.assertEqual(words[0]['granularity'], 'syllable')
        self.assertEqual(''.join(u['text'] for u in words[0]['display_units']), '가나!')
        self.assertTrue(words[0]['display_units'][1]['extension'])
        self.assertIsNone(words[0]['display_units'][2]['pitch'])
        self.assertEqual(stats['fallback_words'], 0)
        words[0]['units'][1]['alignment']['status'] = 'unaligned'
        styles.map(words, samples, track(samples, RATE, None))
        self.assertEqual(words[0]['granularity'], 'word_fallback')
        self.assertEqual(len(words[0]['display_units']), 1)
        self.assertLessEqual(len(styles.history['duration']), 2)

    def test_real_yin_tone_and_silence_gating(self):
        config = LiveConfig()
        tone = np.sin(np.arange(RATE, dtype=np.float32)*2*np.pi*180/RATE)*.2
        pitched = live_pitch(tone, config)
        self.assertGreater(pitched.voiced.sum(), 80)
        self.assertAlmostEqual(float(np.median(pitched.f0_hz[pitched.voiced])), 180, delta=3)
        silent = live_pitch(np.zeros(RATE, dtype='f4'), config)
        self.assertEqual(silent.voiced.sum(), 0)

    def test_numpy_gap_serializes_as_json_boolean(self):
        styles = OnlineStyles(LiveConfig(warmup_units=1))
        word = dict(text='가', start=0., end=.5, gap_before=np.float64(.2))
        stats = styles.map([word], np.full(RATE,.2,dtype='f4'), track(np.zeros(RATE)))
        json.dumps({'words':[word], 'statistics':stats}, allow_nan=False)


if __name__ == '__main__': unittest.main()
