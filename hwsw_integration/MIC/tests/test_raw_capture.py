import csv
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from MIC.raw_capture import SAMPLE_RATE, RawCapture


def stereo(left, right):
    return np.column_stack([left, right]).astype("<i2").tobytes()


class RawCaptureTests(unittest.TestCase):
    def test_export_per_mic_csv_and_wav_excludes_warmup(self):
        capture = RawCapture(warmup=.5, seconds=.5)
        n = SAMPLE_RATE  # warmup + measurement frames
        ramp = np.arange(n, dtype=np.int16)
        capture.add(0, 100, stereo(ramp, -ramp))
        capture.add(1, 7, stereo(ramp + 1, ramp + 2))
        with tempfile.TemporaryDirectory() as directory:
            info = capture.export(directory)
            self.assertTrue(info["raw_capture_complete"])
            self.assertEqual(info["raw_samples_per_mic"], [n] * 4)
            with (Path(directory) / "MIC2_raw.csv").open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), n)
            self.assertEqual(int(rows[0]["sample_index"]), 100)
            self.assertEqual(int(rows[5]["pcm16"]), -5)
            self.assertEqual(rows[0]["phase"], "warmup")
            self.assertEqual(rows[-1]["phase"], "measurement")
            with wave.open(str(Path(directory) / "MIC3.wav")) as audio:
                self.assertEqual(audio.getnframes(), n - SAMPLE_RATE // 2)
                first = np.frombuffer(audio.readframes(1), dtype="<i2")[0]
            self.assertEqual(first, SAMPLE_RATE // 2 + 1)

    def test_gap_is_zero_filled_and_extra_packets_ignored_after_target(self):
        capture = RawCapture(warmup=0, seconds=.01)
        total = capture.total_frames
        capture.add(0, 0, stereo(np.zeros(total), np.zeros(total)))
        capture.add(0, total, stereo(np.ones(8), np.ones(8)))  # past target: ignored
        self.assertEqual(capture.counts[0], total)
        fresh = RawCapture(warmup=0, seconds=1)
        fresh.add(1, 0, stereo(np.full(4, 7), np.full(4, 7)))
        fresh.add(1, 10, stereo(np.full(4, 9), np.full(4, 9)))  # device dropped frames 4..9
        self.assertEqual(fresh.counts[1], 14)
        self.assertEqual(fresh.gaps[1], [(4, 6)])
        with tempfile.TemporaryDirectory() as directory:
            fresh.add(0, 0, stereo(np.zeros(14), np.zeros(14)))
            info = fresh.export(directory)
            with (Path(directory) / "MIC3_raw.csv").open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
        self.assertEqual(info["raw_gap_frames"], [0, 6])
        self.assertEqual([r["phase"] for r in rows[3:11]], ["measurement"] + ["gap"] * 6 + ["measurement"])
        self.assertEqual([int(r["pcm16"]) for r in rows[3:11]], [7, 0, 0, 0, 0, 0, 0, 9])
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            fresh.add(1, 12, stereo(np.zeros(4), np.zeros(4)))

    def test_memory_limit_and_bad_payload(self):
        capture = RawCapture(warmup=0, seconds=1, max_bytes=16)
        with self.assertRaisesRegex(ValueError, "memory limit"):
            capture.add(0, 0, stereo(np.zeros(8), np.zeros(8)))
        with self.assertRaises(ValueError):
            capture.add(0, 0, b"123")


if __name__ == "__main__":
    unittest.main()
