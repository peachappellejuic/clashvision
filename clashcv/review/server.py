"""Local web page for reviewing recordings. Standard library only; listens on this computer only."""
from __future__ import annotations

import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .clip import Clip, clips
from .store import ReviewStore

PAGE = Path(__file__).with_name("page.html")


def make_server(store: ReviewStore, port: int = 8765) -> ThreadingHTTPServer:
    open_clips = {name: Clip(store, name) for name in clips(store)}

    def state(name: str) -> dict:
        s = open_clips[name].state()
        return s | store.vocabulary({t["cls"] for t in s["tracks"] if t["by"] == "human"})

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # keeps the connection open: playback fetches 20 frames a second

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
                elif path == "/api/clips":
                    self._json(sorted(open_clips))
                elif path.startswith("/api/clip/"):
                    self._json(state(path[len("/api/clip/"):]))
                elif path.startswith("/frame/"):
                    name, k = path[len("/frame/"):].split("/")
                    self._send(200, open_clips[name].frame_path(int(k)).read_bytes(), "image/jpeg")
                else:
                    self._json({"error": "not found"}, 404)
            except (KeyError, ValueError, FileNotFoundError):
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            if not self._local():
                return
            body = self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 1_000_000))
            clip = open_clips.get(self.path.removeprefix("/api/clip/"))
            if self.headers.get("Content-Type") != "application/json" or clip is None:
                return self._json({"error": "bad request"}, 400)
            try:
                e = json.loads(body)
                clip.edit(e)
                s = state(clip.name)
                if e["op"] in ("watched", "skip", "unskip"):
                    del s["tracks"]  # unchanged and large
                self._json(s)
            except (KeyError, TypeError, ValueError) as e:
                self._json({"error": str(e)}, 400)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(store: ReviewStore, port: int = 8765, open_browser: bool = True) -> None:
    srv = make_server(store, port)
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    print(f"review page: {url}\nevery fix is saved as you go - press Ctrl+C here when you're finished")
    if open_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        srv.server_close()
