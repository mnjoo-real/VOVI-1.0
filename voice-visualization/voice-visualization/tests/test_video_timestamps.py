import unittest
from backend.asr import ASRResult, ASRSegment, ASRWord, STTConfig
from backend.preprocess import build_timeline
from scripts.benchmark_video_pipeline import bounded_video_result


class VideoTimestampTests(unittest.TestCase):
    def test_overlap_and_overrun_are_bounded_and_original_remains_strict(self):
        raw = ASRResult('ko', .9, 4., [
            ASRSegment('a', 0., 2., [ASRWord('a', .1, 1.9)]),
            ASRSegment('b', 1.9, 4.2, [ASRWord('b', 1.9, 4.2)]),
            ASRSegment('outside', 4.2, 5., [])])
        with self.assertRaises(ValueError):
            build_timeline(raw, 'audio', STTConfig(), 'fixture')
        repaired = bounded_video_result(raw)
        self.assertEqual([(s.start, s.end) for s in repaired.segments], [(0., 2.), (2., 4.)])
        timeline = build_timeline(repaired, 'audio', STTConfig(), 'fixture')
        self.assertEqual(timeline.segments[1].words[0].timing_source, 'segment_fallback')
        self.assertTrue(any('VIDEO_TIMESTAMP_RECOVERY' in w and 'outside' in w for w in repaired.warnings))
        self.assertEqual(raw.segments[1].start, 1.9)
        self.assertEqual(raw.warnings, [])
        self.assertEqual(repaired.segments[1].words[0].start, 1.9, 'do not fabricate word times')

    def test_valid_result_is_unchanged(self):
        raw = ASRResult('ko', .9, 4., [ASRSegment('a', .2, 3., [ASRWord('a', .3, 2.)])])
        self.assertEqual(bounded_video_result(raw), raw)


if __name__ == '__main__': unittest.main()
