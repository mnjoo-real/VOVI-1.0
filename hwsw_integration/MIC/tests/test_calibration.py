import asyncio
import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from MIC.calibration import DIRECTION_FRAME, TrialFiles, choose_threshold, load_trials, score
from MIC.analyze import analyze
from MIC import record
from pc.protocol import AUTH, MAGIC, encode_audio


def metadata(label, split="calibration", source="hardware"):
    return dict(label=label, split=split, source=source, gains=[1.] * 4,
                noise_power=[0.] * 4, floor=.008)


def measurements(left, right):
    return [dict(raw_power=p, gain_power=p, noise_adjusted_power=p, rms=p ** .5,
                 peak=p ** .5, clip_fraction=0, window_packets=32)
            for p in (right, right, left, left)]


class CalibrationTests(unittest.TestCase):
    def test_symmetric_threshold_and_unknown_errors(self):
        rows = [dict(trial_id=str(i), label=label, d_db=db, active=1)
                for i, (label, db) in enumerate((("LEFT", 5), ("RIGHT", -5),
                                                 ("CENTER", -1), ("CENTER", 1)))]
        best, _ = choose_threshold(rows, [0, .5, 1, 2, 3, 5])
        self.assertEqual(best["threshold_db"], 1)
        self.assertEqual(best["macro_f1"], 1)
        rows[0]["active"] = 0
        report = score(rows, 1)
        self.assertEqual(report["confusion"]["LEFT"]["UNKNOWN"], 1)
        self.assertLess(report["macro_f1"], 1)
        with self.assertRaisesRegex(ValueError, "Need calibration"):
            choose_threshold(rows[:1], [1, 2])

    def test_center_offset_shifts_symmetric_thresholds(self):
        from MIC.calibration import center_offset
        rows = [dict(trial_id="t", label=label, d_db=db, active=1)
                for label, db in (("LEFT", .3), ("CENTER", -1.1), ("CENTER", -1.2), ("RIGHT", -1.6))]
        self.assertAlmostEqual(center_offset(rows), -1.15)
        self.assertLess(score(rows, .3)["accuracy"], 1)
        shifted = score(rows, .3, -1.15)
        self.assertEqual(shifted["accuracy"], 1)
        self.assertEqual(shifted["offset_db"], -1.15)
        best, _ = choose_threshold(rows, [0, .1, .2, .3, .4, .5], -1.15)
        self.assertEqual(best["macro_f1"], 1)
        with self.assertRaisesRegex(ValueError, "CENTER"):
            center_offset([r for r in rows if r["label"] != "CENTER"])

    def test_four_csv_files_and_incomplete_simulator_exclusion(self):
        with tempfile.TemporaryDirectory() as directory:
            for source, status in (("hardware", "complete"), ("hardware", "interrupted"),
                                   ("simulator", "complete")):
                trial = TrialFiles(directory, metadata("LEFT", source=source))
                db, prediction = trial.write(.5, measurements(.1, .01), [8000] * 2, [31] * 2, 3, .008)
                trial.close(status)
                self.assertEqual(prediction, "LEFT")
                self.assertAlmostEqual(db, 10, places=5)
                for mic in range(1, 5):
                    with (trial.path / f"MIC{mic}.csv").open(encoding="utf-8-sig", newline="") as handle:
                        row = list(csv.DictReader(handle))[0]
                    self.assertEqual(int(row["mic"]), mic)
                    self.assertEqual(row["label"], "LEFT")
                    self.assertEqual(row["direction_frame"], DIRECTION_FRAME)
                    self.assertEqual(row["wearer_side"], "RIGHT" if mic <= 2 else "LEFT")
            rows, manifests = load_trials(directory)
            self.assertEqual(len(rows), 1)
            self.assertEqual(len(manifests), 1)

    def test_legacy_direction_frame_is_preserved_and_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = TrialFiles(directory, metadata("LEFT"))
            trial.write(.5, measurements(.1, .01), [8000] * 2, [31] * 2, 3, .008)
            trial.close("complete")
            manifest = trial.path / "metadata.json"
            meta = json.loads(manifest.read_text(encoding="utf-8"))
            del meta["direction_frame"]
            manifest.write_text(json.dumps(meta), encoding="utf-8")
            before = {p.name: p.read_bytes() for p in trial.path.iterdir()}
            with self.assertWarnsRegex(UserWarning, "old/unknown direction frame"):
                rows, manifests = load_trials(directory)
            self.assertEqual(rows, [])
            self.assertEqual(manifests, [])
            self.assertEqual(before, {p.name: p.read_bytes() for p in trial.path.iterdir()})

    def test_validation_is_not_used_to_select_threshold(self):
        with tempfile.TemporaryDirectory() as directory:
            conditions = [("LEFT", .1, .01), ("CENTER", .1, .1), ("RIGHT", .01, .1)]
            for label, left, right in conditions:
                trial = TrialFiles(directory, metadata(label))
                trial.write(.5, measurements(left, right), [8000] * 2, [31] * 2, 3, .008)
                trial.close("complete")
            calibration_report = analyze(directory, 0, 12, .25)
            trial = TrialFiles(directory, metadata("LEFT", split="validation"))
            trial.write(.5, measurements(.01, .1), [8000] * 2, [31] * 2, 3, .008)
            trial.close("complete")
            report = analyze(directory, 0, 12, .25)
            self.assertEqual(report["candidate_threshold_db"], calibration_report["candidate_threshold_db"])
            self.assertEqual(report["validation"]["accuracy"], 0)
            self.assertFalse(report["validation_has_all_classes"])
            self.assertTrue((Path(directory) / "threshold_scores.csv").exists())

    def test_explicit_trial_selection_and_separate_report_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            ids = []
            for label, left, right in (("LEFT", .1, .01), ("CENTER", .1, .1), ("RIGHT", .01, .1)):
                trial = TrialFiles(directory, metadata(label))
                trial.write(.5, measurements(left, right), [8000] * 2, [31] * 2, 3, .008)
                trial.close("complete")
                ids.append(trial.trial_id)
            extra = TrialFiles(directory, metadata("CENTER"))
            extra.write(.5, measurements(.1, .01), [8000] * 2, [31] * 2, 3, .008)
            extra.close("complete")
            output = Path(directory) / "reports"
            report = analyze(directory, 0, 12, .25, ids, output)
            self.assertEqual(report["calibration"]["rows"], 3)
            self.assertEqual(set(report["trial_ids"]), set(ids))
            self.assertEqual(report["baseline_3db"]["accuracy"], 1)
            self.assertTrue((output / "threshold_report.json").exists())
            self.assertFalse((Path(directory) / "threshold_report.json").exists())
            with self.assertRaisesRegex(ValueError, "Requested trials"):
                load_trials(directory, ["missing-id"])


class PreviewTests(unittest.TestCase):
    def test_preview_matches_0_run_screens(self):
        from PIL import Image
        from MIC import preview
        import ser_oled1
        self.assertEqual(preview.direction("LEFT"), ser_oled1.render_emoji("neutral", "LEFT"))
        self.assertEqual(preview.direction("UNKNOWN"), ser_oled1.render_emoji("neutral", None))
        with tempfile.TemporaryDirectory() as directory:
            preview.save(Path(directory) / "out", preview.direction("RIGHT"), preview.caption("LEFT 측정 → RIGHT"))
            for name in ("oled1_latest.png", "oled2_latest.png"):
                with Image.open(Path(directory) / "out" / name) as image:
                    self.assertEqual(image.size, (512, 256))  # 0_RUN saves 4x upscaled previews
            self.assertEqual(sorted(p.name for p in (Path(directory) / "out").iterdir()),
                             ["oled1_latest.png", "oled2_latest.png"])

    def test_preview_held_open_by_a_viewer_does_not_raise(self):
        from MIC import preview
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            preview.save(out, preview.direction("LEFT"), preview.caption("first"))
            with (out / "oled2_latest.png").open("rb"):  # Windows refuses to replace a file open like this
                ok = preview.save(out, preview.direction("RIGHT"), preview.caption("second"))
            self.assertIsInstance(ok, bool)  # no exception; recording would continue
            self.assertTrue(preview.save(out, preview.direction("RIGHT"), preview.caption("second")))


class RecorderTests(unittest.IsolatedAsyncioTestCase):
    async def test_wifi_protocol_recording_and_packet_loss(self):
        for corrupt, no_oled, dropped in ((False, False, False), (True, False, False), (False, True, False),
                                          (False, True, True)):
            with self.subTest(corrupt=corrupt, no_oled=no_oled, dropped=dropped), \
                    tempfile.TemporaryDirectory() as directory:
                args = SimpleNamespace(host="127.0.0.1", port=8765, token="test", label="LEFT",
                    split="calibration", source="simulator", distance=1, angle=None, note="unit test",
                    mic_gain=[1.] * 4, noise_power=[0.] * 4, floor=.008, threshold=3,
                    seconds=1, warmup=.512, interval=.25, output=Path(directory), wait=2,
                    no_oled=no_oled, highpass=150.)
                reader = asyncio.StreamReader()
                reader.feed_data(AUTH.pack(MAGIC, b"test".ljust(32, b"\0")))
                for seq in range(100):
                    for group in (0, 1):
                        if dropped and group == 1 and 20 <= seq < 25:
                            continue  # firmware dropped the oldest 5 packets of group 1 during a stall
                        sequence = seq + 1 if corrupt and seq == 10 and group == 1 else seq
                        pcm = np.full((256, 2), 6000 if group == 1 else 1000, np.int16)
                        reader.feed_data(encode_audio(group, sequence, seq * 256, pcm))
                reader.feed_eof()

                class Writer:
                    def __init__(self):
                        self.sent = bytearray()

                    def write(self, data):
                        self.sent.extend(data)

                    async def drain(self):
                        await asyncio.sleep(0)

                    def close(self):
                        pass

                    async def wait_closed(self):
                        pass

                writer = Writer()

                class Server:
                    async def __aenter__(self):
                        return self

                    async def __aexit__(self, *args):
                        pass

                async def start_server(accept, host, port):
                    accept(reader, writer)
                    return Server()

                with (patch.object(record.asyncio, "start_server", side_effect=start_server),
                      patch.object(record.preview, "caption", return_value=bytes(1024)) as caption_mock,
                      patch.object(record.preview, "direction", return_value=bytes(1024)) as direction_mock):
                    success = await asyncio.wait_for(record.record(args), 3)
                self.assertEqual(success, not corrupt)
                manifest = next(Path(directory).glob("*/metadata.json"))
                meta = json.loads(manifest.read_text(encoding="utf-8"))
                self.assertEqual(meta["status"], "error" if corrupt else "complete")
                self.assertNotIn("token", meta)
                self.assertEqual(meta["oled_updates"], not no_oled)
                self.assertTrue(writer.sent.startswith(b"OKAY"))
                if no_oled:
                    self.assertEqual(writer.sent, b"OKAY")
                    caption_mock.assert_not_called()
                    direction_mock.assert_not_called()
                if not corrupt:
                    self.assertGreater(meta["rows"], 0)
                self.assertEqual(meta.get("gaps", []),
                                 [{"group": 1, "at_s": .32, "missing_s": .08}] if dropped else [])

    async def test_energy_stream_recording(self):
        from pc.protocol import encode_energy
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(host="127.0.0.1", port=8765, token="test", label="LEFT", split="calibration",
                                   source="simulator", distance=.5, angle=None, note="energy", mic_gain=[1.] * 4,
                                   noise_power=[0.] * 4, floor=.002, threshold=3, seconds=1, warmup=.512,
                                   interval=.25, output=Path(directory), wait=2, no_oled=True, highpass=150.,
                                   stream="energy")
            reader = asyncio.StreamReader()
            reader.feed_data(AUTH.pack(MAGIC, b"test".ljust(32, b"\0")))
            for seq in range(100):
                if 30 <= seq < 34:
                    continue  # both groups lose 4 packets: gap is logged, trial continues
                for group in (0, 1):  # LEFT (group 1) 10 dB louder
                    reader.feed_data(encode_energy(group, seq, seq * 256, 256, (1e-4, 1e-4) if group else (1e-5, 1e-5)))
            reader.feed_eof()
            sent = bytearray()

            class Writer:
                def write(self, data): sent.extend(data)
                async def drain(self): await asyncio.sleep(0)
                def close(self): pass
                async def wait_closed(self): pass

            class Server:
                async def __aenter__(self): return self
                async def __aexit__(self, *a): pass

            async def start_server(accept, host, port):
                accept(reader, Writer())
                return Server()

            with patch.object(record.asyncio, "start_server", side_effect=start_server):
                self.assertTrue(await asyncio.wait_for(record.record(args), 3))
            self.assertEqual(bytes(sent), b"OKEN")
            meta = json.loads(next(Path(directory).glob("*/metadata.json")).read_text(encoding="utf-8"))
            self.assertEqual((meta["status"], meta["stream"]), ("complete", "energy"))
            self.assertEqual(len(meta["gaps"]), 2)
            with next(Path(directory).glob("*/direction.csv")).open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertTrue(rows and all(r["prediction"] == "LEFT" for r in rows))
            self.assertAlmostEqual(float(rows[-1]["d_db"]), 10, places=3)


if __name__ == "__main__":
    unittest.main()
