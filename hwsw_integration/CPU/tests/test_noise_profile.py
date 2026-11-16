import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from pc import noise_profile
from pc.server import DirectionEstimator


class NoiseProfileTests(unittest.TestCase):
    def test_build_subtracts_noise_and_sets_floor_from_residual(self):
        rng = np.random.default_rng(1)
        base = np.array([1e-6, 3e-5, 2e-6, 2e-5])  # MIC2/MIC4 noisier, as measured
        windows = base * rng.uniform(.8, 1.2, (60, 4))
        profile = noise_profile.build(windows)
        np.testing.assert_allclose(profile["noise_power"], np.median(windows, axis=0))
        residual = np.maximum(windows - np.median(windows, axis=0), 0)
        side = np.maximum(residual[:, :2].mean(1), residual[:, 2:].mean(1))
        self.assertAlmostEqual(profile["floor"], 2 * np.sqrt(np.percentile(side, 95)))
        self.assertEqual(profile["floors"]["all"], profile["floor"])
        single = np.maximum(residual[:, 0], residual[:, 2])
        self.assertAlmostEqual(profile["floors"]["1_3"], 2 * np.sqrt(np.percentile(single, 95)))
        self.assertEqual(noise_profile.floor_for(profile, "1_3"), profile["floors"]["1_3"])
        self.assertEqual(noise_profile.floor_for({"floor": .003}, "1_3"), .003)  # older profiles
        # noise itself stays below the floor after subtraction; speech 10x the noise passes
        est = DirectionEstimator(floor=profile["floor"], noise_powers=profile["noise_power"])
        for w in windows[:32]:
            for g in (0, 1):
                est.feed_energy(g, w[2 * g:2 * g + 2])
        self.assertEqual(est.direction(), ("UNKNOWN", None))
        loud = DirectionEstimator(floor=profile["floor"], noise_powers=profile["noise_power"])
        for w in windows[:32]:
            for g in (0, 1):
                loud.feed_energy(g, w[2 * g:2 * g + 2] + 3e-4)
        self.assertEqual(loud.direction()[0], "CENTER")

    def test_build_rejects_bad_input(self):
        for bad in (np.zeros((3, 4)), np.zeros((10, 3)), -np.ones((10, 4))):
            with self.assertRaises(ValueError):
                noise_profile.build(bad)

    def test_load_checks_filter_and_gains(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "noise_profile.json"
            path.write_text(json.dumps({"floor": .001, "noise_power": [0] * 4, "highpass_hz": 150,
                                        "gains": [1, 1, 1, 1]}), encoding="utf-8")
            self.assertEqual(noise_profile.load(path, 150, [1, 1, 1, 1])["floor"], .001)
            with self.assertRaisesRegex(ValueError, "high-pass"):
                noise_profile.load(path, 0, [1, 1, 1, 1])
            with self.assertRaisesRegex(ValueError, "gains"):
                noise_profile.load(path, 150, [1, 2, 1, 1])


if __name__ == "__main__":
    unittest.main()
