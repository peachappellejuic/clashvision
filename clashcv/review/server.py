"""Local web page for reviewing labels. Standard library only; listens on this computer only."""
from __future__ import annotations

import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .store import ReviewStore

PAGE = Path(__file__).with_name("page.html")


def make_server(store: ReviewStore, port: int = 8765) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code: int, body: bytes, kind: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj).encode())

        def _local(self) -> bool:
            """Refuse requests other websites make through your browser."""
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            if host in ("127.0.0.1", "localhost"):
                return True
            self._json({"error": "local requests only"}, 403)
            return False

        def do_GET(self):
            if not self._local():
                return
            path = self.path.split("?")[0]
            try:
                if path == "/":
                    self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                elif path == "/api/summary":
                    self._json(store.summary())
                elif path.startswith("/api/frame/"):
                    self._json(store.load(path[len("/api/frame/"):]))
                elif path.startswith("/image/"):
                    self._send(200, store.image_path(path[len("/image/"):]).read_bytes(), "image/jpeg")
                else:
                    self._json({"error": "not found"}, 404)
            except (KeyError, FileNotFoundError):
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            if not self._local():
                return
            if self.headers.get("Content-Type") != "application/json" or not self.path.startswith("/api/frame/"):
                return self._json({"error": "bad request"}, 400)
            try:
                d = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 4_000_000)))
                n = store.save(self.path[len("/api/frame/"):], d["status"], d["boxes"], d.get("relabels", []))
                self._json({"ok": True, "propagated": n})
            except (KeyError, TypeError, ValueError) as e:
                self._json({"error": str(e)}, 400)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(store: ReviewStore, port: int = 8765, open_browser: bool = True) -> None:
    srv = make_server(store, port)
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    print(f"review page: {url}\nevery frame is saved as you go - press Ctrl+C here when you're finished")
    if open_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        srv.server_close()
