import json
from pathlib import Path
import tempfile
import unittest

from MIC.calibration import TrialFiles
from MIC import noise_profile as cli


def noise_trial(directory, highpass=150.):
    trial = TrialFiles(directory, dict(label="NOISE", split="calibration", source="hardware", gains=[1.] * 4,
                                       noise_power=[0.] * 4, floor=.002, highpass_hz=highpass))
    for i in range(20):
        p = [1e-6, 3e-5, 2e-6, 2e-5]
        jitter = 1 + .1 * ((i % 5) - 2)
        measurements = [dict(raw_power=v * 9, gain_power=v * jitter, noise_adjusted_power=v * jitter,
                             rms=(v * jitter) ** .5, peak=.01, clip_fraction=0, window_packets=32) for v in p]
        trial.write(i * .5, measurements, [8000 * i] * 2, [i] * 2, 3, .002)
    trial.close("complete")
    return trial.path


class NoiseProfileCliTests(unittest.TestCase):
    def test_profile_from_newest_noise_trial(self):
        with tempfile.TemporaryDirectory() as directory:
            path = noise_trial(directory)
            self.assertEqual(cli.find_noise_trial(directory), path)
            profile = cli.main(path, None, 2.0)
            saved = json.loads((Path(directory) / "noise_profile.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["source_trial"], path.name)
            self.assertEqual(saved["highpass_hz"], 150.)
            self.assertAlmostEqual(saved["noise_power"][1], 3e-5)
            self.assertGreater(profile["floor"], 0)

    def test_unfiltered_noise_trial_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "high-pass"):
                cli.main(noise_trial(directory, highpass=0), None, 2.0)


if __name__ == "__main__":
    unittest.main()
