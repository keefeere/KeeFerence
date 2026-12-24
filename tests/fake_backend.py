#!/usr/bin/env python3
"""A fake inference backend for tests: /health, /v1/models, a streaming chat completion.

Stands in for Xolotl/PolyStrata/llama.cpp so the dispatcher's switching, proxying and auth are testable without a
GPU. It prints its identity so a test can tell which family answered.
"""
from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

NAME = "unset"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self._json({"status": "ok", "backend": NAME})
        elif self.path == "/v1/models":
            self._json({"data": [{"id": NAME}, {"id": NAME + "-alt"}]})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        if self.path == "/v1/chat/completions" and body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for i in range(3):
                chunk = json.dumps({"backend": NAME, "seq": i}).encode()
                self.wfile.write(f"{len(chunk):X}\r\n".encode() + chunk + b"\r\n")
                self.wfile.flush()
                time.sleep(0.01)
            self.wfile.write(b"0\r\n\r\n")
        elif self.path == "/v1/chat/completions":
            self._json({"object": "chat.completion", "backend": NAME, "model": body.get("model")})
        else:
            self._json({"error": "not found"}, 404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--name", default="unset")
    a = ap.parse_args()
    global NAME
    NAME = a.name
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"fake backend {NAME} on {a.host}:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
