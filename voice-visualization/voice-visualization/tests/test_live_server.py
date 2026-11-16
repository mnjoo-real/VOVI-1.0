from http.client import HTTPConnection
import json
import threading
import unittest
import numpy as np
from backend.live import LiveConfig
from scripts.serve_live import LiveServer
from tests.test_live import FakeModels


class LiveHTTPTests(unittest.TestCase):
    def setUp(self):
        models = FakeModels()
        models.provider = None
        models.alignment_error = 'synthetic'
        self.server = LiveServer(('127.0.0.1', 0), LiveConfig(), models)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
    def tearDown(self):
        self.server.shutdown(); self.server.server_close(); self.thread.join()
    def request(self, path, body=b'', headers=None):
        conn = HTTPConnection('127.0.0.1', self.server.server_port, timeout=5)
        conn.request('POST', '/api/live/'+path, body=body, headers=headers or {})
        response = conn.getresponse()
        status, result = response.status, json.loads(response.read())
        conn.close()
        return status, result
    def test_session_auth_sequence_rejection_final_and_restart(self):
        status, data = self.request('start')
        self.assertEqual(status, 200)
        headers = {'X-Live-Session':data['session'], 'X-Live-Sequence':'0'}
        self.assertEqual(self.request('start')[0], 409)
        self.assertEqual(self.request('chunk')[0], 404)
        self.assertEqual(self.request('chunk', b'bad', headers)[0], 400)
        status, data = self.request('chunk', np.zeros(8000, dtype='<f4').tobytes(), headers)
        self.assertEqual(status, 200)
        self.assertEqual(data['next_sequence'], 1)
        self.assertEqual(self.request('chunk', b'', headers)[0], 400)
        headers['X-Live-Sequence'] = '1'
        self.assertTrue(self.request('finish', headers=headers)[1]['closed'])
        self.assertEqual(self.request('start')[0], 200)
    def test_cross_site_rejected_and_request_size_bounded(self):
        self.assertEqual(self.request('start', headers={'Origin':'https://example.com'})[0], 403)
        # Oversize is rejected from headers before reading/allocating the body.
        # Sending unread bytes before HTTP/1.0 close can cause a Windows TCP reset.
        self.assertEqual(self.request('start', headers={'Content-Length':'64001'})[0], 400)
        self.assertIsNone(self.server.session)

    def test_colab_proxy_accepts_only_configured_origin_and_keeps_session_auth(self):
        origin = 'https://8000-test.prod.colab.dev'
        headers = {'Host':'8000-test.prod.colab.dev', 'Origin':origin}
        self.assertEqual(self.request('start', headers=headers)[0], 403)
        self.server.trusted_origin = origin
        status, data = self.request('start', headers=headers)
        self.assertEqual(status, 200)
        self.assertEqual(self.request('chunk', headers=headers)[0], 404)
        other = dict(headers, Origin='https://other.prod.colab.dev')
        self.assertEqual(self.request('abort', headers=other)[0], 403)
        headers['X-Live-Session'] = data['session']
        self.assertTrue(self.request('abort', headers=headers)[1]['closed'])

    def test_colab_origin_validation(self):
        for origin in ('https://example.com', 'https://test.prod.colab.dev.evil.com',
                       'http://test.prod.colab.dev', 'https://test.prod.colab.dev/path'):
            with self.subTest(origin=origin), self.assertRaises(ValueError):
                LiveServer(('127.0.0.1', 0), LiveConfig(), trusted_origin=origin)

    def test_colab_page_capability_handles_proxy_headers_and_keeps_session_auth(self):
        self.server.trusted_origin = 'https://8000-test.prod.colab.dev'
        conn = HTTPConnection('127.0.0.1', self.server.server_port, timeout=5)
        conn.request('GET', '/api/live/page-access')
        response = conn.getresponse()
        self.assertEqual(response.status, 200)
        self.assertEqual(response.getheader('Cache-Control'), 'no-store')
        self.assertIsNone(response.getheader('Access-Control-Allow-Origin'))
        token = json.loads(response.read())['access_token']
        conn.close()
        proxy_headers = {'Host':'rewritten.internal:8000', 'Origin':'null'}
        self.assertEqual(self.request('start', headers=proxy_headers)[0], 403)
        self.assertEqual(self.request('start', headers=dict(proxy_headers,
            **{'X-Live-Page-Access':'invalid'}))[0], 403)
        headers = dict(proxy_headers, **{'X-Live-Page-Access':token})
        status, data = self.request('start', headers=headers)
        self.assertEqual(status, 200)
        self.assertEqual(self.request('chunk', headers=headers)[0], 404)
        headers['X-Live-Session'] = data['session']
        self.assertTrue(self.request('abort', headers=headers)[1]['closed'])
        self.server.trusted_origin = None
        self.assertEqual(self.request('start', headers=headers)[0], 403)


if __name__ == '__main__': unittest.main()
