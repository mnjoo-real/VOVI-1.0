"""Loopback-only microphone captions, using cached ASR/CTC models."""
import argparse
from dataclasses import asdict, replace
from functools import partial
import json
from pathlib import Path
import secrets
import sys
import threading
import time
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.serve import ReplayHandler
from http.server import ThreadingHTTPServer
from backend.live import LiveConfig, LiveSession, Models, RATE
import numpy as np


class LiveServer(ThreadingHTTPServer):
    def __init__(self, address, config, models=None, trusted_origin=None):
        self.trusted_origin = None
        if trusted_origin:
            parsed = urlsplit(trusted_origin)
            if (parsed.scheme != 'https' or not parsed.hostname
                    or not parsed.hostname.endswith('.prod.colab.dev')
                    or parsed.username or parsed.password or parsed.port
                    or parsed.path not in ('', '/') or parsed.query or parsed.fragment):
                raise ValueError('Expected one exact HTTPS Colab proxy origin')
            self.trusted_origin = 'https://' + parsed.netloc
        super().__init__(address, partial(LiveHandler, directory=str(ROOT)))
        self.config, self.models = config, models
        # Colab can rewrite Host/Origin at its authenticated proxy boundary.
        # A same-origin-readable, random capability authenticates that browser
        # without trusting arbitrary forwarded headers or enabling CORS.
        self.page_access_token = secrets.token_urlsafe(32)
        self.live_lock = threading.Lock()
        self.session = None
        self.token = None


class LiveHandler(ReplayHandler):
    def do_GET(self):
        if urlsplit(self.path).path == '/api/live/page-access':
            if not self.server.trusted_origin:
                return self.reply(404, dict(error='Colab page access is disabled'))
            return self.reply(200, dict(access_token=self.server.page_access_token))
        return super().do_GET()

    def reply(self, status, data):
        body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        server = self.server
        # Require this exact loopback origin, including port; no cross-site access.
        port = server.server_address[1]
        hosts = {f'127.0.0.1:{port}', f'localhost:{port}'}
        origins = {f'http://{host}' for host in hosts}
        if server.trusted_origin:
            hosts.add(urlsplit(server.trusted_origin).netloc)
            origins.add(server.trusted_origin)
        origin = self.headers.get('Origin')
        page_access = self.headers.get('X-Live-Page-Access', '')
        proxy_authenticated = bool(server.trusted_origin and page_access and
            secrets.compare_digest(page_access, server.page_access_token))
        if not proxy_authenticated and (self.headers.get('Host') not in hosts or (origin and origin not in origins)):
            return self.reply(403, dict(error='Use the local live-caption page'))
        if not server.live_lock.acquire(blocking=False):
            return self.reply(409, dict(error='Live inference is busy'))
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 <= size <= int(RATE*server.config.chunk_seconds*2)*4:
                raise ValueError('PCM request exceeds chunk limit')
            path = urlsplit(self.path).path
            body = self.rfile.read(size)
            if len(body) != size:
                raise ValueError('Incomplete PCM body')
            if server.session and time.monotonic()-server.session.touched > 120:
                server.session = server.token = None
            if path == '/api/live/start':
                if server.session:
                    return self.reply(409, dict(error='A microphone session is already active'))
                options = json.loads(body) if body else {}
                if not isinstance(options,dict) or type(options.get('emotion',False)) is not bool:
                    raise ValueError('Start options require a boolean emotion flag')
                if server.models is None:
                    server.models = Models(server.config)
                enabled = options.get('emotion',server.config.emotion_enabled)
                if enabled:
                    prepare = getattr(server.models,'prepare_emotion',None)
                    if prepare:
                        prepare()
                session_config = replace(server.config,emotion_enabled=enabled)
                server.session = LiveSession(server.models, session_config)
                server.token = secrets.token_urlsafe(32)
                return self.reply(200, dict(session=server.token, sample_rate=RATE,
                    chunk_seconds=server.config.chunk_seconds,
                    config=asdict(session_config),
                    emotion_available=enabled and getattr(server.models,'emotion',None) is not None,
                    emotion_warning=getattr(server.models,'emotion_error',None) if enabled else None,
                    emotion_metadata=getattr(getattr(server.models,'emotion',None),'metadata',None) if enabled else None,
                    stt={**asdict(server.models.stt), 'model':Path(server.models.stt.model).name},
                    alignment_available=server.models.provider is not None,
                    alignment_warning=server.models.alignment_error))
            if server.session is None or not secrets.compare_digest(self.headers.get('X-Live-Session', ''), server.token):
                return self.reply(404, dict(error='Live session is missing or expired'))
            if path == '/api/live/abort':
                server.session = server.token = None
                return self.reply(200, dict(closed=True))
            if path not in ('/api/live/chunk', '/api/live/finish'):
                return self.reply(404, dict(error='Unknown live endpoint'))
            if size % 4:
                raise ValueError('PCM byte length must be divisible by four')
            sequence = int(self.headers.get('X-Live-Sequence', '-1'))
            result = server.session.feed(np.frombuffer(body, dtype='<f4'), sequence, path.endswith('/finish'))
            if result['closed']:
                server.session = server.token = None
            return self.reply(200, result)
        except ValueError as error:
            return self.reply(400, dict(error=str(error)))
        except Exception as error:
            server.session = server.token = None
            return self.reply(500, dict(error=str(error)))
        finally:
            server.live_lock.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()
    server = LiveServer(('127.0.0.1', args.port), LiveConfig.load())
    print(f'Live captions: http://127.0.0.1:{args.port}/frontend/live.html', flush=True)
    print('Cached models load on Start; no automatic model downloads.', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
