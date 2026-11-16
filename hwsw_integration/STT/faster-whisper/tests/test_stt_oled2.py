import asyncio
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stt_oled2  # noqa: E402
from pc.protocol import AUTH, DISPLAY, FRAME_BYTES, MAGIC, encode_audio  # noqa: E402
import numpy as np  # noqa: E402


class DeviceSessionTest(unittest.IsolatedAsyncioTestCase):
    async def test_transcript_reaches_oled2_and_audio_is_drained(self):
        async def fake_transcribe(mic_config, backend, sink, args):
            await sink.show("안녕하세요 테스트입니다", final=True)
            await asyncio.sleep(30)

        args = SimpleNamespace(token="tok", active_session=False, screen=1, png=None,
                               mic_config={}, loaded_whisper=None, model="x", compute_type="int8",
                               vad_rms=.012, silence_sec=.6, max_sec=8.0, hold_sec=3.0)
        with patch.object(stt_oled2, "transcribe", fake_transcribe), \
             patch.object(stt_oled2, "make_backend", lambda a: None):
            server = await asyncio.start_server(
                lambda r, w: stt_oled2.device_connection(r, w, args), "127.0.0.1", 0)
            port = server.sockets[0].getsockname()[1]
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(AUTH.pack(MAGIC, b"tok".ljust(32, b"\0")))
            self.assertEqual(await reader.readexactly(4), b"OKAY")
            pair = np.zeros((256, 2), dtype=np.int16)
            for seq in range(3):
                writer.write(encode_audio(0, seq, seq * 256, pair))
            header = await asyncio.wait_for(reader.readexactly(DISPLAY.size), 5)
            magic, kind, screen, rev, length = DISPLAY.unpack(header)
            self.assertEqual((magic, kind, screen, length), (MAGIC, 1, 1, FRAME_BYTES))
            frame = await reader.readexactly(length)
            self.assertTrue(any(frame))
            writer.close()
            server.close()
            await asyncio.sleep(.1)
            self.assertFalse(args.active_session)

    async def test_bad_token_rejected(self):
        args = SimpleNamespace(token="tok", active_session=False, screen=1, png=None, hold_sec=3.0)
        server = await asyncio.start_server(
            lambda r, w: stt_oled2.device_connection(r, w, args), "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(AUTH.pack(MAGIC, b"bad".ljust(32, b"\0")))
        self.assertEqual(await reader.readexactly(4), b"NOPE")
        writer.close()
        server.close()


if __name__ == "__main__":
    unittest.main()
