"""End-to-end: the front switches which fake engine is resident, proxies JSON and SSE, and enforces auth.

Nothing here touches a GPU: two copies of tests/fake_backend.py stand in for two engines.
"""
from __future__ import annotations

import http.client
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from keeference.dispatcher import Dispatcher, _make_handler  # noqa: E402
from http.server import ThreadingHTTPServer  # noqa: E402

FAKE = str(ROOT / "tests" / "fake_backend.py")


def free_port() -> int:
    import socket

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class LiveFrontTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.a, self.b, self.front = free_port(), free_port(), free_port()
        fams = {
            "xolotl": {
                "id": "xolotl", "engine": "xolotl", "model_name": "m-xol", "port": self.a, "aliases": ["xol"],
                "argv": [sys.executable, FAKE, "--port", "{port}", "--host", "127.0.0.1", "--name", "xolotl"],
                "health_path": "/health", "models_path": "/v1/models", "ready_timeout": 30,
            },
            "llama": {
                "id": "llama", "engine": "llama.cpp", "port": self.b, "aliases": ["llama"],
                "argv": [sys.executable, FAKE, "--port", "{port}", "--host", "127.0.0.1", "--name", "llama"],
                "health_path": "/health", "models_path": "/v1/models", "ready_timeout": 30,
            },
        }
        self.disp = Dispatcher({"families": fams, "default_family": "xolotl"}, Path(self.tmp.name) / "logs")
        self.server = ThreadingHTTPServer(("127.0.0.1", self.front), _make_handler(self.disp))
        import threading

        self.t = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.t.start()
        self.addCleanup(self._teardown)

    def _teardown(self):
        self.server.shutdown()
        self.server.server_close()
        self.disp.stop_all()

    def _call(self, method, path, body=None, token=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.front, timeout=60)
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        conn.request(method, path, json.dumps(body).encode() if body is not None else None, headers)
        resp = conn.getresponse()
        raw = resp.read()
        conn.close()
        return resp.status, raw

    def test_models_endpoint_does_not_start_an_engine(self):
        """A control plane polls /v1/models; that poll must not cold-load tens of GB onto the GPU."""
        status, raw = self._call("GET", "/v1/models", token=None)
        self.assertEqual(status, 200)
        self.assertIsNone(self.disp.active)
        data = json.loads(raw)["data"]
        ids = {row["id"] for row in data}
        self.assertIn("m-xol", ids)                      # declared, from the registry
        self.assertTrue(all(row["status"] == "declared" for row in data))

    def test_models_endpoint_proxies_the_live_backend_when_one_is_resident(self):
        self._call("POST", "/v1/chat/completions", {"model": "llama"})
        status, raw = self._call("GET", "/v1/models")
        self.assertEqual(status, 200)
        ids = {row["id"] for row in json.loads(raw)["data"]}
        self.assertIn("llama-alt", ids)                  # only a live backend reports this
        self.assertIsNotNone(self.disp.active)

    def test_index_page_is_served_without_token_but_control_plane_requires_it(self):
        """The page needs no key; data and actions do."""
        self.disp.front_token = "s3cret"
        conn = http.client.HTTPConnection("127.0.0.1", self.front, timeout=15)
        conn.request("GET", "/")
        resp = conn.getresponse()
        body = resp.read().decode()
        self.assertEqual(resp.status, 200)
        self.assertIn("text/html", resp.getheader("Content-Type"))
        self.assertEqual(resp.getheader("Cache-Control"), "no-store")
        self.assertEqual(resp.getheader("X-Content-Type-Options"), "nosniff")
        csp = resp.getheader("Content-Security-Policy") or ""
        self.assertIn("connect-src 'self'", csp)
        self.assertIn("KeeFerence", body)
        conn.close()
        # without a token the page is there, the data is not
        self.assertEqual(self._call("GET", "/dispatch/status")[0], 401)

    def test_query_key_authorizes_control_plane_and_page(self):
        """An \"Open\" link from a dashboard carries the key in the query; the page and the API accept it."""
        self.disp.front_token = "s3cret"
        self.assertEqual(self._call("GET", "/dispatch/status")[0], 401)
        status, raw = self._call("GET", "/dispatch/status?key=s3cret")
        self.assertEqual(status, 200)
        self.assertIn("families", json.loads(raw))
        # a wrong key is a 401 too, and it does not replace the header
        conn = http.client.HTTPConnection("127.0.0.1", self.front, timeout=15)
        conn.request("GET", "/dispatch/status?key=nope", headers={"Authorization": "Bearer s3cret"})
        resp = conn.getresponse(); resp.read(); conn.close()
        self.assertEqual(resp.status, 401)

    def test_index_page_starts_no_engine(self):
        self._call("GET", "/")
        self.assertIsNone(self.disp.active)

    def test_first_request_starts_selected_family(self):
        status, raw = self._call("POST", "/v1/chat/completions", {"model": "llama", "messages": []})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["backend"], "llama")
        self.assertEqual(self.disp.active.key, "llama")

    def test_switch_stops_the_previous_engine(self):
        self._call("POST", "/v1/chat/completions", {"model": "xol"})
        first = self.disp.active.proc.pid
        status, raw = self._call("POST", "/dispatch/switch", {"family": "llama"})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["switched_to"], "llama")
        self.assertEqual(self.disp.active.key, "llama")
        self.assertNotEqual(self.disp.active.proc.pid, first)
        status, status_body = self._call("GET", "/dispatch/status")
        self.assertEqual(status, 200)
        st = json.loads(status_body)
        self.assertFalse(st["families"]["xolotl"]["resident"])
        self.assertTrue(st["families"]["llama"]["resident"])

    def test_active_family_handles_unrelated_model(self):
        self._call("POST", "/v1/chat/completions", {"model": "llama"})
        status, raw = self._call("POST", "/v1/chat/completions", {"model": "totally-unknown"})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["backend"], "llama")

    def test_models_are_discovered_from_the_live_backend(self):
        self._call("POST", "/v1/chat/completions", {"model": "llama"})
        status, raw = self._call("GET", "/dispatch/models")
        self.assertEqual(status, 200)
        inv = json.loads(raw)
        by_family = {}
        for row in inv["data"]:
            by_family.setdefault(row["family"], set()).add(row["id"])
        # the live backend reports its real ids, so they show up next to the declared ones
        self.assertEqual(by_family["llama"], {"llama", "llama-alt"})
        # a family that never started still lists what the registry declared about it, but nothing invented
        self.assertEqual(by_family["xolotl"], {"m-xol"})
        self.assertEqual(inv["active_family"], "llama")

    def test_proxied_response_keeps_content_length(self):
        """Dropping content-length while keeping keep-alive is what made a client hang until timeout."""
        self._call("POST", "/v1/chat/completions", {"model": "llama"})
        conn = http.client.HTTPConnection("127.0.0.1", self.front, timeout=15)
        conn.request("GET", "/v1/models")
        resp = conn.getresponse()
        body = resp.read()
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.getheader("Content-Length"), str(len(body)))
        self.assertIsNone(resp.getheader("Transfer-Encoding"))
        conn.close()

    def test_streaming_body_survives_the_proxy(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.front, timeout=60)
        conn.request("POST", "/v1/chat/completions",
                     json.dumps({"model": "llama", "stream": True}).encode(),
                     {"Content-Type": "application/json"})
        resp = conn.getresponse()
        raw = resp.read().decode()
        conn.close()
        self.assertEqual(resp.status, 200)
        self.assertEqual(raw.count("seq"), 3)
        self.assertIn("llama", raw)

    def test_control_plane_requires_token_when_configured(self):
        self.disp.front_token = "s3cret"
        status, _ = self._call("GET", "/dispatch/status")
        self.assertEqual(status, 401)
        status, _ = self._call("GET", "/dispatch/status", token="s3cret")
        self.assertEqual(status, 200)
        status, _ = self._call("POST", "/v1/chat/completions", {"model": "llama"})
        self.assertEqual(status, 401)
        status, raw = self._call("POST", "/v1/chat/completions", {"model": "llama"}, token="s3cret")
        self.assertEqual(status, 200)

    def test_backend_stops_when_it_cannot_start(self):
        fams = {"broken": {"id": "broken", "engine": "broken", "port": free_port(), "aliases": ["broken"],
                           "argv": [sys.executable, "-c", "import sys; sys.exit(3)"],
                           "health_path": "/health", "ready_timeout": 3}}
        self.disp.families.update(fams)
        self.disp.families["broken"]["port"] = free_port()
        with self.assertRaises(RuntimeError):
            self.disp.ensure("broken")
        self.assertIsNone(self.disp.active)

    def test_dead_backend_is_replaced_not_reused(self):
        self._call("POST", "/v1/chat/completions", {"model": "llama"})
        pid = self.disp.active.proc.pid
        self.disp.active.proc.terminate()
        self.disp.active.proc.wait(timeout=30)
        time.sleep(0.2)
        status, raw = self._call("POST", "/v1/chat/completions", {"model": "llama"})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["backend"], "llama")
        self.assertNotEqual(self.disp.active.proc.pid, pid)


if __name__ == "__main__":
    unittest.main()
