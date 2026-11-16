import math
import unittest

import numpy as np

from pc.server import DirectionEstimator


class DirectionTests(unittest.TestCase):
    def estimate(self, left, right, threshold=3):
        estimator = DirectionEstimator(threshold_db=threshold)
        for _ in range(32):
            estimator.feed(0, np.full((256, 2), right, np.int16))
            estimator.feed(1, np.full((256, 2), left, np.int16))
        return estimator

    def test_each_mic_uses_wearer_perspective(self):
        for mic, expected in enumerate(("RIGHT", "RIGHT", "LEFT", "LEFT")):
            with self.subTest(mic=mic + 1):
                estimator = DirectionEstimator()
                pcm = np.full((256, 4), 100, np.int16)
                pcm[:, mic] = 6000
                for _ in range(32):
                    estimator.feed(0, pcm[:, :2])
                    estimator.feed(1, pcm[:, 2:])
                direction, db = estimator.direction()
                self.assertEqual(direction, expected)
                self.assertGreater(db, 3) if expected == "LEFT" else self.assertLess(db, -3)

    def test_energy_ratio_matches_figure_and_sign(self):
        for left, right, expected in ((6000, 3000, "LEFT"),
                                      (3000, 6000, "RIGHT"), (3000, 3000, "CENTER")):
            with self.subTest(left=left, right=right):
                direction, db = self.estimate(left, right).direction()
                self.assertEqual(direction, expected)
                self.assertAlmostEqual(db, 10 * math.log10(left ** 2 / right ** 2), places=5)

    def test_threshold_boundaries_are_inclusive_center(self):
        for left, right in ((6000, 3000), (3000, 6000)):
            estimator = self.estimate(left, right)
            _, db = estimator.direction()
            estimator.threshold = abs(db)
            self.assertEqual(estimator.direction()[0], "CENTER")
            estimator.threshold -= .001
            self.assertEqual(estimator.direction()[0], "LEFT" if db > 0 else "RIGHT")

    def test_silence_and_insufficient_data_are_unknown(self):
        self.assertEqual(DirectionEstimator().direction(), ("UNKNOWN", None))
        self.assertEqual(self.estimate(0, 0).direction(), ("UNKNOWN", None))
        self.assertEqual(self.estimate(10, 1).direction(), ("UNKNOWN", None))

    def test_gain_calibration_can_remove_channel_bias(self):
        estimator = DirectionEstimator(gains=(.5, .5, 1, 1))
        for _ in range(32):
            estimator.feed(0, np.full((256, 2), 6000, np.int16))
            estimator.feed(1, np.full((256, 2), 3000, np.int16))
        direction, db = estimator.direction()
        self.assertEqual(direction, "CENTER")
        self.assertAlmostEqual(db, 0)


if __name__ == "__main__":
    unittest.main()
