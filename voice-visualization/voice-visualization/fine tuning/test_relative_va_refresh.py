"""Synthetic engineering tests; no human emotion or temporal accuracy claims."""
from dataclasses import replace
import json
import math
from pathlib import Path
import tempfile
import unittest

from relative_va_refresh import RelativeVARefresh, RefreshConfig, SPACE, replay


def observation(timestamp, point, **extra):
    return dict(timestamp_seconds=timestamp, session_id='synthetic-session',
                speaker_id='synthetic-speaker', provider='synthetic-test',
                calibration_id='synthetic-survey-space-fixture', coordinate_space=SPACE,
                reliable=True, valence=point[0], arousal=point[1], **extra)


class RefreshTests(unittest.TestCase):
    def controller(self, **config):
        return RelativeVARefresh(RefreshConfig(**{'smoothing_seconds': 0, **config}))

    def initialized(self, label='neutral', **config):
        c = self.controller(**config)
        first = c.update(observation(0, c.centers[label]))
        self.assertFalse(first['refreshed'])
        second = c.update(observation(.5, c.centers[label]))
        self.assertTrue(second['refreshed'])
        self.assertEqual(second['emoji_id'], label)
        return c

    def test_static_different_emotions_have_same_zero_delta(self):
        # A counterexample to identifying a state using deltas alone.
        c = self.controller()
        angry = [c.centers['angry']]*3
        happy = [c.centers['heart_eyes']]*3
        self.assertEqual([math.dist(a, b) for a, b in zip(angry, angry[1:])],
                         [math.dist(a, b) for a, b in zip(happy, happy[1:])])

    def test_initial_default_is_not_a_neutral_prediction(self):
        c = self.controller()
        d = c.update(observation(0, c.centers['angry']))
        self.assertEqual((d['emoji_id'], d['display_source']), ('neutral', 'default'))
        d = c.update(observation(.5, c.centers['angry']))
        self.assertEqual((d['emoji_id'], d['reason']), ('angry', 'initialized'))

    def test_one_spike_does_not_change_display(self):
        c = self.initialized()
        self.assertEqual(c.update(observation(1, c.centers['angry']))['emoji_id'], 'neutral')
        self.assertEqual(c.update(observation(1.5, c.centers['neutral']))['emoji_id'], 'neutral')

    def test_persistent_step_switches_and_stays_without_repeated_refresh(self):
        c = self.initialized()
        c.update(observation(2, c.centers['angry']))
        d = c.update(observation(2.5, c.centers['angry']))
        self.assertEqual((d['emoji_id'], d['reason']), ('angry', 'changed'))
        self.assertFalse(c.update(observation(3, c.centers['angry']))['refreshed'])

    def test_gradual_drift_uses_last_refresh_anchor_not_previous_frame(self):
        c = self.initialized('grinning_smiling_eyes')
        start, end = c.centers['grinning_smiling_eyes'], c.centers['heart_eyes']
        decisions = []
        for i in range(1, 101):
            point = tuple(a+(b-a)*i/100 for a, b in zip(start, end))
            decisions.append(c.update(observation(.5+i*.1, point)))
        self.assertEqual(decisions[-1]['emoji_id'], 'heart_eyes')
        self.assertEqual(sum(d['refreshed'] for d in decisions), 1)
        self.assertLess(math.dist(start, end)/100, c.config.movement_ratio*math.dist(start, end))

    def test_boundary_jitter_is_held_by_margin(self):
        c = self.initialized('grinning_smiling_eyes')
        a, b = c.centers['grinning_smiling_eyes'], c.centers['heart_eyes']
        for i in range(30):
            fraction = .49 if i % 2 else .51
            p = tuple(x+(y-x)*fraction for x, y in zip(a, b))
            d = c.update(observation(2+i*.1, p))
            self.assertEqual(d['emoji_id'], 'grinning_smiling_eyes')
            self.assertFalse(d['refreshed'])

    def test_distance_is_normalized_for_short_and_long_transitions(self):
        spacings = []
        for label in ['crying', 'angry']:
            c = self.initialized()
            d = c.update(observation(2, c.centers[label]))
            self.assertAlmostEqual(d['normalized_movement'], 1)
            spacings.append(d['transition_spacing'])
        self.assertGreater(spacings[1], 3*spacings[0])

    def test_unreliable_gap_breaks_persistence_and_holds_old_emoji(self):
        c = self.initialized('angry')
        c.update(observation(2, c.centers['neutral']))
        bad = observation(2.5, (None, None)); bad['reliable'] = False
        self.assertEqual(c.update(bad)['reason'], 'unreliable_hold')
        d = c.update(observation(3, c.centers['neutral']))
        self.assertEqual(d['emoji_id'], 'angry')
        self.assertFalse(d['refreshed'])
        self.assertEqual(c.update(observation(3.5, c.centers['neutral']))['emoji_id'], 'neutral')

    def test_long_gap_reacquires_without_fabricated_delta(self):
        c = self.initialized('angry')
        d = c.update(observation(20, c.centers['heart_eyes']))
        self.assertTrue(d['gap_reacquisition'])
        self.assertEqual(d['normalized_movement'], 0)
        self.assertEqual(d['emoji_id'], 'angry')
        d = c.update(observation(20.5, c.centers['heart_eyes']))
        self.assertEqual(d['reason'], 'reacquired')

    def test_context_change_resets_evidence_and_default(self):
        for key in ['session_id', 'speaker_id', 'provider', 'calibration_id']:
            c = self.initialized('angry')
            o = observation(0, c.centers['heart_eyes']); o[key] = 'new-context'
            d = c.update(o)
            self.assertTrue(d['context_reset'])
            self.assertEqual((d['emoji_id'], d['display_source']), ('neutral', 'default'))

    def test_duplicate_or_reverse_time_cannot_count_toward_persistence(self):
        c = self.initialized()
        for timestamp in [.5, .1]:
            with self.assertRaises(ValueError):
                c.update(observation(timestamp, c.centers['angry']))

    def test_raw_uncalibrated_space_and_missing_provenance_are_rejected(self):
        for key, value in [('coordinate_space', 'audeering-raw'), ('calibration_id', ''),
                           ('speaker_id', ''), ('reliable', 1)]:
            c = self.controller(); o = observation(0, (.4, .5)); o[key] = value
            with self.assertRaises(ValueError): c.update(o)

    def test_nonfinite_and_unsupported_points_hold_without_clipping(self):
        for p in [(float('nan'), 0), (float('inf'), 0), (True, 0), (None, 0), (3, 0), (-2, -2)]:
            c = self.initialized('angry')
            d = c.update(observation(2, p))
            self.assertEqual(d['emoji_id'], 'angry')
            self.assertFalse(d['evidence_valid'])
            self.assertIsNone(d['smoothed_va'])

    def test_smoothing_uses_elapsed_time(self):
        c = RelativeVARefresh(RefreshConfig(smoothing_seconds=1))
        c.update(observation(0, c.centers['neutral']))
        d = c.update(observation(.5, c.centers['angry']))
        for observed, target in zip(d['smoothed_va'], c.centers['angry']):
            self.assertAlmostEqual(observed, (1-math.exp(-.5))*target)

    def test_minimum_hold_prevents_immediate_reversal(self):
        c = self.initialized(minimum_hold_seconds=3)
        c.update(observation(1, c.centers['angry']))
        d = c.update(observation(1.5, c.centers['angry']))
        self.assertEqual(d['reason'], 'minimum_hold')
        self.assertEqual(c.update(observation(3.5, c.centers['angry']))['emoji_id'], 'angry')

    def test_explicit_reset_removes_all_history(self):
        c = self.initialized('angry'); c.reset()
        self.assertFalse(c.initialized)
        self.assertIsNone(c.anchor)
        self.assertEqual(c.display_id, 'neutral')

    def test_invalid_config_is_rejected(self):
        for change in [{'movement_ratio': 0}, {'margin_ratio': 1}, {'smoothing_seconds': -1},
                       {'minimum_observations': 1}, {'minimum_observations': 2.5},
                       {'persistence_seconds': float('nan')}, {'maximum_gap_seconds': 0}]:
            with self.assertRaises(ValueError): replace(RefreshConfig(), **change)

    def test_replay_is_deterministic_and_does_not_modify_source(self):
        with tempfile.TemporaryDirectory() as temp:
            source, out1, out2 = [Path(temp)/x for x in ['source.jsonl', 'out1.jsonl', 'out2.jsonl']]
            c = self.controller()
            text = ''.join(json.dumps(observation(t, c.centers['angry']))+'\n' for t in [0, .5, 1])
            source.write_text(text, encoding='utf-8')
            replay(source, out1); replay(source, out2)
            self.assertEqual(out1.read_bytes(), out2.read_bytes())
            self.assertEqual(source.read_text(encoding='utf-8'), text)
            with self.assertRaises(ValueError): replay(source, source)
            source.write_text(json.dumps({'wav_id': 'unordered-dataset-row'})+'\n', encoding='utf-8')
            with self.assertRaises(ValueError): replay(source, out1)
            self.assertEqual(out1.read_bytes(), out2.read_bytes())


if __name__ == '__main__':
    unittest.main()
