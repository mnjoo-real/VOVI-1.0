"""Window/time-coordinate checks independent of model inference."""
import unittest
from plot_temporal_va import windows


class WindowTests(unittest.TestCase):
    def test_full_windows_use_end_times_and_cover_eof_once(self):
        plan = windows(105, 10, 3, 1)
        self.assertEqual(plan[0], (0, 30))
        self.assertEqual(plan[-1], (75, 105))
        self.assertEqual(len(plan), 9)
        self.assertEqual(len({end for _, end in plan}), len(plan))
        self.assertTrue(all(end-start == 30 for start, end in plan))

    def test_grid_aligned_eof_is_not_duplicated(self):
        self.assertEqual(windows(50, 10, 3, 1), [(0, 30), (10, 40), (20, 50)])

    def test_short_recording_is_explicit_short_window_not_padded(self):
        self.assertEqual(windows(20, 10, 3, 1), [(0, 20)])

    def test_invalid_timing_is_rejected(self):
        for args in [(0, 10, 3, 1), (50, 0, 3, 1), (50, 10, 0, 1),
                     (50, 10, 3, float('nan')), (50, 10, 3, .001)]:
            with self.assertRaises(ValueError): windows(*args)


if __name__ == '__main__':
    unittest.main()
