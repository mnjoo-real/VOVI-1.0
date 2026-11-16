import asyncio
import contextlib
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from pc import local_mic, server
from pc.backends import Caption
from pc.protocol import AUTH, MAGIC, encode_audio


class MicrophoneFormatTests(unittest.TestCase):
    def test_native_rate_fallback_when_16khz_is_unsupported(self):
        class SD:
            PortAudioError = RuntimeError

            @staticmethod
            def query_devices(device, kind):
                return {"name": "test microphone", "max_input_channels": 2,
                        "default_samplerate": 48000}

            @staticmethod
            def check_input_settings(**kwargs):
                if kwargs["samplerate"] != 48000:
                    raise RuntimeError("unsupported rate")

        with patch.object(local_mic, "sounddevice_module", return_value=SD):
            config = local_mic.select_input(3)
        self.assertEqual(config, {"device": 3, "name": "test microphone",
                                  "samplerate": 48000, "channels": 1})

    def test_callback_copies_input_and_reports_drops(self):
        mic = local_mic.LocalMicrophone({})
        data = np.full((320, 2), .25, np.float32)
        mic.callback(data, 320, None, False)
        data[:] = 0
        np.testing.assert_array_equal(mic.blocks.get_nowait(), np.full(320, .25, np.float32))
        for _ in range(51):
            mic.callback(data, 320, None, False)
        self.assertIn("overflow", mic.error)
        other = local_mic.LocalMicrophone({})
        other.callback(data, 320, None, "input overflow")
        self.assertIn("input overflow", other.error)
        self.assertTrue(other.blocks.empty())


class CaptureTests(unittest.IsolatedAsyncioTestCase):
    async def test_capture_chunking_resampling_and_cancellation(self):
        for rate in (16000, 44100, 48000):
            with self.subTest(rate=rate):
                closed = []

                class Stream:
                    def __init__(self, **kwargs):
                        self.kwargs = kwargs

                    def start(self):
                        n = self.kwargs["blocksize"]
                        data = np.column_stack((np.full(n, .2, np.float32),
                                                np.full(n, -.8, np.float32)))
                        for _ in range(40):
                            self.kwargs["callback"](data, n, None, False)

                    def close(self):
                        closed.append(True)
                        self.kwargs["finished_callback"]()

                config = {"device": 1, "name": "test", "samplerate": rate, "channels": 2}
                mic = local_mic.LocalMicrophone(config)
                audio_queue = asyncio.Queue(maxsize=10)
                with patch.object(local_mic, "sounddevice_module",
                                  return_value=SimpleNamespace(InputStream=Stream)):
                    task = asyncio.create_task(mic.run(audio_queue, 8000))
                    try:
                        chunk = await asyncio.wait_for(audio_queue.get(), timeout=5)
                    finally:
                        task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await task
                self.assertEqual(chunk.shape, (8000,))
                self.assertEqual(chunk.dtype, np.float32)
                np.testing.assert_allclose(chunk[100:-100], .2, atol=1e-4)
                self.assertEqual(closed, [True])
                self.assertIsNone(mic.error)


class SessionTests(unittest.IsolatedAsyncioTestCase):
    async def test_laptop_stt_esp32_direction_and_disconnect_cleanup(self):
        class Writer:
            def get_extra_info(self, key):
                return ("test", 1)

            def write(self, data):
                pass

            async def drain(self):
                await asyncio.sleep(0)

            def close(self):
                self.closed = True

            async def wait_closed(self):
                pass

        class Backend:
            def __init__(self):
                self.audio = []

            async def on_audio(self, mono):
                self.audio.append(mono.copy())
                return [Caption("laptop transcript")]

        for fail in (False, True):
            with self.subTest(capture_failure=fail):
                stopped = asyncio.Event()
                processed = asyncio.Event()
                directions = []
                captions = []
                backend = Backend()
                reader, writer = asyncio.StreamReader(), Writer()
                args = SimpleNamespace(token="test", active_session=False,
                                       direction_db=3, direction_floor=.008,
                                       mic_gain=[1] * 4, noise_power=[0] * 4,
                                       stt_input="laptop", audio_queue=12, stt_chunk=8000,
                                       mic_config={"name": "fake"})

                class Microphone:
                    def __init__(self, config):
                        pass

                    async def run(self, audio_queue, chunk_size):
                        try:
                            audio_queue.put_nowait(np.full(chunk_size, .125, np.float32))
                            await processed.wait()
                            if fail:
                                raise RuntimeError("test capture failure")
                            await asyncio.Future()
                        finally:
                            stopped.set()

                def render_caption(text, *args, **kwargs):
                    captions.append(text)
                    if text == "laptop transcript":
                        processed.set()
                    return bytes(1024)

                def render_direction(emotion="neutral", direction="UNKNOWN", *args):
                    directions.append(direction)
                    return bytes(1024)

                async def feed():
                    reader.feed_data(AUTH.pack(MAGIC, b"test".ljust(32, b"\0")))
                    for seq in range(40):
                        for group in (0, 1):
                            level = 10000 if group == 0 else 100
                            pcm = np.full((256, 2), level, np.int16)
                            reader.feed_data(encode_audio(group, seq, seq * 256, pcm))
                            await asyncio.sleep(0)
                    if not fail:
                        await processed.wait()
                        reader.feed_eof()

                with (patch.object(server, "make_backend", return_value=backend),
                      patch.object(server, "LocalMicrophone", Microphone),
                      patch.object(server, "render_caption", side_effect=render_caption),
                      patch.object(server, "render_emotion_direction", side_effect=render_direction)):
                    if fail:
                        with self.assertLogs("vovi.server", level="ERROR") as logs:
                            await asyncio.wait_for(asyncio.gather(
                                server.device_connection(reader, writer, args), feed()), timeout=3)
                        self.assertIn("test capture failure", "\n".join(logs.output))
                    else:
                        await asyncio.wait_for(asyncio.gather(
                            server.device_connection(reader, writer, args), feed()), timeout=3)
                        self.assertIn("RIGHT", directions)
                self.assertEqual(len(backend.audio), 1)
                np.testing.assert_allclose(backend.audio[0], .125)
                self.assertIn("laptop transcript", captions)
                self.assertTrue(stopped.is_set())
                self.assertFalse(args.active_session)
                self.assertTrue(writer.closed)


if __name__ == "__main__":
    unittest.main()
