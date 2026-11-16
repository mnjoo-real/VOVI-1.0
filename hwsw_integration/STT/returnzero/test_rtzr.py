"""Offline test of the RTZR engine against a fake streaming server (no credentials, no network)."""
import asyncio
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rtzr_oled2 as rtzr  # noqa: E402


class FakeTokens:
    calls = 0

    def get(self):
        FakeTokens.calls += 1
        return "fake-token"


class RtzrEngineTests(unittest.IsolatedAsyncioTestCase):
    async def test_one_session_per_utterance_with_partials_and_final(self):
        from websockets.asyncio.server import serve
        sessions = []

        async def handler(ws):
            got, headers = 0, ws.request.headers
            sessions.append({"auth": headers.get("Authorization"), "path": ws.request.path})
            async for message in ws:
                if message == "EOS":
                    break
                got += len(message)
                if got > 16000 and len(sessions[-1]) == 2:  # after ~0.5 s of audio: one partial
                    sessions[-1]["partial"] = True
                    await ws.send(json.dumps({"final": False, "alternatives": [{"text": "안녕"}]}))
            sessions[-1]["bytes"] = got
            await ws.send(json.dumps({"final": True, "alternatives": [{"text": "안녕하세요"}]}))
            await ws.send(json.dumps({"final": True, "alternatives": [{"text": "반갑습니다"}]}))

        async with serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            args = SimpleNamespace(vad_rms=.01, silence_sec=.3, max_sec=15)
            backend = rtzr.RtzrBackend(FakeTokens(), f"ws://127.0.0.1:{port}/v1/transcribe:streaming?x=1", args)
            speech = (np.sin(np.arange(1600) / 5) * .2).astype(np.float32)
            silence = np.zeros(1600, np.float32)
            captions = []
            for chunk in [silence] * 3 + [speech] * 10 + [silence] * 5:  # 1 s speech, then 0.5 s quiet
                captions += await backend.on_audio(chunk)
                await asyncio.sleep(0.01)
            for _ in range(50):
                captions += await backend.on_audio(np.empty(0, np.float32))
                if any(c.final for c in captions):
                    break
                await asyncio.sleep(0.05)

        self.assertEqual(len(sessions), 1)  # silence before/after did not open sessions
        self.assertEqual(sessions[0]["auth"], "bearer fake-token")
        self.assertEqual(sessions[0]["bytes"], (3200 + 9 * 1600 + 3 * 1600) * 2)  # preroll + rest until EOS
        finals = [c.text for c in captions if c.final]
        self.assertEqual(finals, ["안녕하세요 반갑습니다"])
        self.assertIn("안녕", [c.text for c in captions if not c.final])

    def test_env_reader_and_missing_credentials(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text("# c\nRTZR_CLIENT_ID = abc\nRTZR_CLIENT_SECRET='s3'\n", encoding="utf-8")
            env = rtzr.load_env(path)
            self.assertEqual((env["RTZR_CLIENT_ID"], env["RTZR_CLIENT_SECRET"]), ("abc", "s3"))
        with self.assertRaisesRegex(ValueError, "RTZR_CLIENT_ID"):
            rtzr.TokenProvider("https://x", "PUT_YOUR_CLIENT_ID_HERE", "y")


if __name__ == "__main__":
    unittest.main()
