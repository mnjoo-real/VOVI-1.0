"""Real saved alignment artifact checks, without loading a model."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from backend.schemas import Timeline
from backend.syllable_alignment import assert_invariant, file_hash
from backend.alignment_report import alignment_report
ROOT=Path(__file__).resolve().parents[1]


class ProductionAlignmentTests(unittest.TestCase):
    @unittest.skipUnless((ROOT/'data/processed/speech_full_syllable_alignment.json').exists(),'Real alignment artifact not yet generated')
    def test_full_debug_exact_invariance_and_rebase(self):
        read=lambda p:json.loads((ROOT/p).read_text(encoding='utf-8'))
        full=read('data/processed/speech_full_timeline.json');debug=read('data/processed/speech_debug_timeline.json')
        for name,data in [('speech_full_timeline.json',full),('speech_debug_timeline.json',debug)]:
            before=read('data/validation/milestone_6_pre_alignment_archive/'+name)
            assert_invariant(before,data);Timeline.from_dict(data)
        lookup={w['id']:w for s in full['segments'] for w in s['words']};offset=debug['metadata']['debug_clip']['source_start']
        for segment in debug['segments']:
            for word in segment['words']:
                source=lookup[word['id']];self.assertEqual(len(word['units']),len(source['units']))
                for a,b in zip(word['units'],source['units']):
                    self.assertEqual(a['text'],b['text']);self.assertEqual(a['alignment'],b['alignment'])
                    if a['start'] is None:self.assertIsNone(b['start'])
                    else:self.assertAlmostEqual(a['start']+offset,b['start']);self.assertAlmostEqual(a['end']+offset,b['end'])
        report,_,_=alignment_report(full)
        self.assertGreater(report['totals']['aligned_hangul_syllables'],0)
        self.assertEqual(report['timing_quality']['negative_duration'],0)
        self.assertEqual(report['timing_quality']['monotonicity_violations'],0)
        saved=read('data/validation/milestone_6_alignment_report.json')
        for path,expected in saved['protected_audio_f0_hashes'].items():self.assertEqual(file_hash(ROOT/path),expected)
