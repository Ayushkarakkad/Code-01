"""Lightweight local HTTP server for the FAIRFLAG dark-mode multi-page web UI."""

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
import socket
import sys


class NoCacheHTTPRequestHandler(SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()


def _get_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8503
    web_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web_app")
    handler = partial(NoCacheHTTPRequestHandler, directory=web_dir)
    server = ThreadingHTTPServer(("0.0.0.0", port), handler)
    lan_ip = _get_lan_ip()
    print(f"FAIRFLAG Dark-Mode Web App running:", flush=True)
    print(f"  Local URL:   http://localhost:{port}", flush=True)
    print(f"  Network URL: http://{lan_ip}:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
