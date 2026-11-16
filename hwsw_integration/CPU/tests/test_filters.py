import unittest

import numpy as np

from pc.filters import StreamingHighPass
from pc.server import DirectionEstimator


def tone(freq, seconds=1.0, rate=16000):
    return np.sin(2 * np.pi * freq * np.arange(int(seconds * rate)) / rate).astype(np.float32)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x[len(x) // 4:]))))  # skip the start-up transient


class StreamingHighPassTests(unittest.TestCase):
    def test_removes_rumble_and_keeps_speech_band(self):
        hp = StreamingHighPass(150)
        self.assertLess(rms(hp.process(tone(30))), .01)
        self.assertGreater(rms(StreamingHighPass(150).process(tone(1000))), .69)  # sine RMS 0.707

    def test_packet_boundaries_do_not_change_output(self):
        signal = tone(500) + tone(40)
        whole = StreamingHighPass(150).process(signal)
        hp = StreamingHighPass(150)
        pieces = np.concatenate([hp.process(signal[i:i + 256]) for i in range(0, len(signal), 256)])
        np.testing.assert_allclose(whole, pieces, atol=1e-5)

    def test_invalid_cutoff(self):
        for bad in (0, -1, 8000):
            with self.assertRaises(ValueError):
                StreamingHighPass(bad)


class EstimatorHighPassTests(unittest.TestCase):
    def feed_all(self, estimator, rumble_left, rumble_right):
        # Equal 1 kHz speech everywhere; low-frequency rumble only differs between sides.
        speech = tone(1000, 1.0) * .05
        for start in range(0, 16000, 256):
            for group, rumble in ((0, rumble_right), (1, rumble_left)):
                block = speech[start:start + 256] + rumble * tone(30, 1.0)[start:start + 256]
                stereo = np.stack([block, block], axis=1)
                estimator.feed(group, (stereo * 32768).astype(np.int16))

    def test_rumble_biases_direction_only_without_highpass(self):
        plain = DirectionEstimator()
        self.feed_all(plain, rumble_left=.2, rumble_right=0)
        self.assertEqual(plain.direction()[0], "LEFT")
        filtered = DirectionEstimator(highpass_hz=150)
        self.feed_all(filtered, rumble_left=.2, rumble_right=0)
        self.assertEqual(filtered.direction()[0], "CENTER")

    def test_energy_stream_matches_pcm_path(self):
        """Firmware energy packets (high-passed mean squares) must give the PCM path's direction/dB."""
        pcm_est = DirectionEstimator(gains=(1, 1, 1.5, 1.5), highpass_hz=150)
        energy_est = DirectionEstimator(gains=(1, 1, 1.5, 1.5))
        filters = [StreamingHighPass(150) for _ in range(4)]
        rng = np.random.default_rng(0)
        for _ in range(40):
            for group in (0, 1):
                stereo = (rng.normal(0, 3000 * (group + 1), (256, 2))).astype(np.int16)
                pcm_est.feed(group, stereo)
                norm = stereo.astype(np.float32) / 32768
                ms = [float(np.mean(filters[2 * group + j].process(norm[:, j]) ** 2)) for j in range(2)]
                energy_est.feed_energy(group, ms)
        (label_a, db_a), (label_b, db_b) = pcm_est.direction(), energy_est.direction()
        self.assertEqual(label_a, label_b)
        self.assertAlmostEqual(db_a, db_b, places=4)

    def test_payload_size_and_energy_packet(self):
        from pc.protocol import AUDIO, ENERGY, KIND_ENERGY, KIND_PCM, encode_energy, payload_size
        self.assertEqual(payload_size(KIND_PCM, 256), 1024)
        self.assertEqual(payload_size(KIND_ENERGY, 256), 8)
        packet = encode_energy(1, 7, 1792, 256, (0.25, 0.5))
        self.assertEqual(len(packet), AUDIO.size + 8)
        self.assertEqual(AUDIO.unpack(packet[:AUDIO.size])[1:], (KIND_ENERGY, 1, 256, 7, 1792))
        self.assertEqual(ENERGY.unpack(packet[AUDIO.size:]), (0.25, 0.5))
        with self.assertRaises(ValueError):
            payload_size(1, 256)

    def test_offset_centres_thresholds(self):
        from pc.direction import classify
        self.assertEqual(classify(-1.0, .3), "RIGHT")
        self.assertEqual(classify(-1.0, .3, -1.15), "CENTER")
        self.assertEqual(classify(-1.6, .3, -1.15), "RIGHT")
        self.assertEqual(classify(.3, .3, -1.15), "LEFT")
        est = DirectionEstimator(threshold_db=.3, offset_db=-1.15)
        for _ in range(32):
            for g, level in ((0, 1.3e-4), (1, 1e-4)):  # right ~1.1 dB louder = the CENTER asymmetry
                est.feed_energy(g, (level, level))
        self.assertEqual(est.direction()[0], "CENTER")

    def test_mic_pair_selection(self):
        from pc.direction import group_powers
        powers = [1e-6, 9e-6, 4e-6, 1e-6]  # MIC1..4
        self.assertEqual(group_powers(powers, "1_3"), (4e-6, 1e-6))
        self.assertEqual(group_powers(powers, "2_4"), (1e-6, 9e-6))
        self.assertEqual(group_powers(powers), ((4e-6 + 1e-6) / 2, (1e-6 + 9e-6) / 2))
        est = DirectionEstimator(threshold_db=1, floor=1e-4, mics="1_3")
        for _ in range(32):
            est.feed_energy(0, (1e-6, 9e-6))
            est.feed_energy(1, (4e-6, 1e-6))
        label, db = est.direction()
        self.assertEqual(label, "LEFT")  # MIC3 6 dB above MIC1; "all" would say RIGHT
        self.assertAlmostEqual(db, 10 * np.log10(4), places=3)
        with self.assertRaises(ValueError):
            DirectionEstimator(mics="1_4")

    def test_reset_group_forgets_one_bus(self):
        estimator = DirectionEstimator()
        self.feed_all(estimator, rumble_left=0, rumble_right=0)
        estimator.reset_group(1)
        self.assertEqual([len(b) for b in estimator.buf], [32, 32, 0, 0])
        self.assertEqual(estimator.direction(), ("UNKNOWN", None))


if __name__ == "__main__":
    unittest.main()
