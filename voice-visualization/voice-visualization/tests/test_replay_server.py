from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from scripts.serve import ReplayHandler


class QuietHandler(ReplayHandler):
    def log_message(self, *args):
        pass


class ReplayServerTests(unittest.TestCase):
    def test_media_ranges_whole_file_head_and_invalid_range(self):
        with TemporaryDirectory() as directory:
            data = bytes(range(256)) * 4
            Path(directory, "audio.wav").write_bytes(data)
            server = ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=directory))
            threading.Thread(target=server.serve_forever, daemon=True).start()
            url = f"http://127.0.0.1:{server.server_port}/audio.wav"
            try:
                for header, expected, bounds in [("bytes=100-199", data[100:200], "100-199"), ("bytes=1000-", data[1000:], "1000-1023"), ("bytes=-10", data[-10:], "1014-1023")]:
                    with urlopen(Request(url, headers={"Range": header})) as response:
                        self.assertEqual(response.status, 206)
                        self.assertEqual(response.headers["Content-Range"], f"bytes {bounds}/1024")
                        self.assertEqual(response.read(), expected)
                with urlopen(url) as response:
                    self.assertEqual(response.status, 200)
                    self.assertEqual(response.headers["Accept-Ranges"], "bytes")
                    self.assertEqual(response.read(), data)
                with urlopen(Request(url, method="HEAD", headers={"Range": "bytes=0-99"})) as response:
                    self.assertEqual(response.status, 206)
                    self.assertEqual(response.headers["Content-Length"], "100")
                    self.assertEqual(response.read(), b"")
                for header in ["bytes=2000-", "bytes=99-10", "bytes=-0", "bytes=", "bytes=0-1,3-4"]:
                    with self.assertRaises(HTTPError) as error:
                        urlopen(Request(url, headers={"Range": header}))
                    self.assertEqual(error.exception.code, 416)
                    error.exception.close()
            finally:
                server.shutdown()
                server.server_close()
