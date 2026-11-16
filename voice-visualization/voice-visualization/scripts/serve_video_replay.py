"""Serve a saved video replay folder; stdlib only, no models or GPU."""
import argparse
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.serve import ReplayHandler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8001)
    args = parser.parse_args()
    folder = args.directory.resolve()
    if not (folder/'manifest.json').is_file():
        raise FileNotFoundError('Saved replay manifest not found: '+str(folder))
    server = ThreadingHTTPServer(('127.0.0.1', args.port), partial(ReplayHandler, directory=str(folder)))
    print(f'READY http://127.0.0.1:{args.port}/index.html (display only)', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
