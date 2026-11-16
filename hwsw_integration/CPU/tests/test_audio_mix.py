"""Run without extra dependencies: python -m unittest discover -s tests -p test_audio_mix.py."""
import asyncio
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from pc.audio_mix import WeightedMicMixer
from pc.protocol import AUTH, MAGIC, encode_audio
from pc import server


class MixerTests(unittest.TestCase):
    def test_each_microphone_can_dominate_and_weights_remain_normalized(self):
        for mic in range(4):
            with self.subTest(mic=mic):
                mixer = WeightedMicMixer()
                channels = np.full((256, 4), 100, dtype=np.int16)
                channels[:, mic] = 12000
                result = []
                for _ in range(100):
                    for group in (0, 1):
                        result.extend(mixer.feed(group, channels[:, group * 2:group * 2 + 2]))
                self.assertGreater(mixer.weights[mic], .99)
                self.assertAlmostEqual(float(mixer.weights.sum()), 1)
                self.assertGreater(float(np.mean(result[-1])), .35)
                self.assertEqual(result[-1].dtype, np.float32)

    def test_equal_channels_do_not_multiply_gain_or_duration(self):
        mixer = WeightedMicMixer()
        result = []
        for _ in range(100):
            for group in (1, 0):
                result.extend(mixer.feed(group, np.full((256, 2), 6000, np.int16)))
        output = np.concatenate(result)
        np.testing.assert_allclose(output, 6000 / 32768, atol=1e-6)
        self.assertLessEqual(len(output), 25600)
        self.assertLess(25600 - len(output), mixer.reserve + mixer.block_size + 2)

    def test_silence_and_gain_clipping(self):
        for value in (0, 30000):
            mixer = WeightedMicMixer(gains=(4, 4, 4, 4))
            output = []
            for _ in range(20):
                for group in (0, 1):
                    output.extend(mixer.feed(group, np.full((256, 2), value, np.int16)))
            mono = np.concatenate(output)
            self.assertTrue(np.all(np.isfinite(mono)))
            self.assertLessEqual(float(np.max(np.abs(mono))), 1)
            if value == 0:
                self.assertFalse(np.any(mono))

    def test_noise_calibration_suppresses_noisy_channel(self):
        mixer = WeightedMicMixer(noise_powers=(.2, 0, 0, 0))
        channels = np.tile(np.array([12000, 6000, 0, 0], np.int16), (256, 1))
        for _ in range(100):
            mixer.feed(0, channels[:, :2])
            mixer.feed(1, channels[:, 2:])
        self.assertGreater(mixer.weights[1], .99)

    def test_stalled_bus_is_rejected_instead_of_silently_dropping_audio(self):
        mixer = WeightedMicMixer()
        with self.assertRaisesRegex(ValueError, "overflow"):
            for _ in range(64):
                mixer.feed(0, np.zeros((256, 2), np.int16))

    def test_independent_packet_sizes_and_slow_clock_drift(self):
        # +/-2000 ppm for 60 simulated seconds, with packet arrival bursts.
        for drift in (-.002, .002):
            with self.subTest(drift=drift):
                mixer = WeightedMicMixer()
                output_count = 0
                secondary_count = 0
                primary_count = 0
                for tick in range(3750):
                    primary_count += 256
                    target = int(primary_count * (1 + drift))
                    packets = [(0, 256)]
                    if tick % 3 == 2:
                        packets.append((1, target - secondary_count))
                        secondary_count = target
                    for group, count in packets:
                        blocks = mixer.feed(group, np.full((count, 2), 1000, np.int16))
                        output_count += sum(map(len, blocks))
                self.assertGreater(output_count, primary_count - 4000)
                self.assertLess(output_count, primary_count)
                self.assertLess(abs(len(mixer.buffers[0]) - len(mixer.buffers[1])), 1000)
                self.assertEqual(np.sign(mixer.rate_adjustment), np.sign(drift))


class ServerMixTests(unittest.IsolatedAsyncioTestCase):
    async def test_server_feeds_one_backend_with_mono_audio(self):
        class Writer:
            def __init__(self):
                self.sent = bytearray()

            def get_extra_info(self, key):
                return ("test", 1)

            def write(self, data):
                self.sent.extend(data)

            async def drain(self):
                await asyncio.sleep(0)

            def close(self):
                pass

            async def wait_closed(self):
                pass

        class Backend:
            def __init__(self):
                self.audio = []

            async def on_audio(self, mono):
                self.audio.append(mono.copy())
                return []

        for mode in ("weighted", "mic1"):
            with self.subTest(mode=mode):
                reader = asyncio.StreamReader()
                writer, backend = Writer(), Backend()
                args = SimpleNamespace(token="test", active_session=False, direction_db=3,
                                       direction_floor=.008, mic_gain=[1] * 4,
                                       noise_power=[0] * 4, stt_input=mode,
                                       audio_queue=12, stt_chunk=8000)

                async def feed():
                    reader.feed_data(AUTH.pack(MAGIC, b"test".ljust(32, b"\0")))
                    for seq in range(160):
                        for group in (0, 1):
                            pcm = np.full((256, 2), 6000, np.int16)
                            reader.feed_data(encode_audio(group, seq, seq * 256, pcm))
                            await asyncio.sleep(0)
                    for _ in range(5):
                        await asyncio.sleep(0)
                    reader.feed_eof()

                with patch.object(server, "make_backend", return_value=backend) as factory:
                    await asyncio.wait_for(asyncio.gather(
                        server.device_connection(reader, writer, args), feed()), timeout=10)
                factory.assert_called_once()
                self.assertTrue(writer.sent.startswith(b"OKAY"))
                self.assertGreaterEqual(len(backend.audio), 4)
                self.assertLessEqual(len(backend.audio), 5)
                for chunk in backend.audio:
                    self.assertEqual(chunk.shape, (8000,))
                    np.testing.assert_allclose(chunk, 6000 / 32768, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
