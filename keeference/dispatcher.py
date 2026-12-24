"""KeeFerence dispatcher: one stable front port, one resident engine at a time.

The front speaks the OpenAI-compatible API the backends already serve; the request's `model` field selects the
family, the family's engine is started on demand, and a family switch stops the previous engine so the GPUs are
free for the next one. Backends stay unchanged and always pinned to loopback.

    python -m keeference.dispatcher --families configs/families.example.json
"""
from __future__ import annotations

import argparse
import http.client
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import registry
from .backend import Backend
from .catalog import Catalog
from . import web

# Upstream request headers we drop: http.client recomputes content-length and Host itself.
HOP_BY_HOP_REQ = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
                  "transfer-encoding", "upgrade", "content-length", "host"}
# Response headers we drop. Note content-length is NOT here: dropping it makes clients wait for a connection
# close that HTTP/1.1 keep-alive never sends, and the request hangs until timeout.
HOP_BY_HOP_RESP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
                   "transfer-encoding", "upgrade", "trailer"}


class Dispatcher:
    def __init__(self, reg: dict, log_dir: Path, front_token: str | None = None):
        self.families = reg["families"]
        self.default_family = reg.get("default_family") or next(iter(self.families))
        self.log_dir = log_dir
        self.front_token = front_token
        self.catalog = Catalog(self.families)
        self.active: Backend | None = None
        self.lock = threading.RLock()

    # ---- family selection ------------------------------------------------------------

    def family_for_model(self, model: str | None) -> str:
        """Exact id/alias match first, then a substring match, then the active family, then the default."""
        if model:
            m = model.strip().lower().rsplit("/", 1)[-1]
            for key, spec in self.families.items():
                names = {key.lower(), str(spec.get("model_name", "")).lower()}
                names |= {str(a).lower() for a in spec.get("aliases", [])}
                names |= {str(c).lower() for c in self.catalog.ids(key)}
                if m in names:
                    return key
            for key, spec in self.families.items():
                needles = {key.lower()} | {str(a).lower() for a in spec.get("aliases", [])}
                if any(n and n in m for n in needles):
                    return key
        if self.active is not None and self.active.alive():
            return self.active.key
        return self.default_family

    def ensure(self, family: str) -> Backend:
        """Guarantee `family` is the resident backend; swap (freeing the GPU) when another one is up."""
        if family not in self.families:
            raise KeyError(family)
        with self.lock:
            current = self.active
            if current is not None and current.key == family and current.alive():
                return current
            if current is not None:
                current.stop()
                self.active = None
            backend = Backend(family, self.families[family], self.log_dir)
            backend.start()
            if not backend.wait_ready():
                backend.stop()
                raise RuntimeError(f"backend {family!r} failed to become ready")
            self.active = backend
            self.catalog.refresh(family, backend.models())
            return backend

    def stop_all(self) -> None:
        with self.lock:
            if self.active is not None:
                self.active.stop()
                self.active = None

    # ---- control plane state ---------------------------------------------------------

    def status(self) -> dict:
        with self.lock:
            active = self.active
            families = {}
            for key, spec in self.families.items():
                running = bool(active and active.key == key and active.alive())
                families[key] = {
                    "engine": spec.get("engine"),
                    "model_name": spec.get("model_name"),
                    "port": spec.get("port"),
                    "aliases": spec.get("aliases", []),
                    "unit": spec.get("unit"),
                    "resident": running,
                    "healthy": bool(active and active.key == key and active.healthy()),
                    "models": self.catalog.ids(key),
                }
            return {
                "active_family": active.key if active else None,
                "default_family": self.default_family,
                "families": families,
            }

    def inventory(self) -> dict:
        """The model list clients pick from: every family, which engine would serve it, what is live now."""
        status = self.status()
        out = []
        for key, fam in status["families"].items():
            for model in fam["models"]:  # catalog.ids() already merges declared ids with what the backend reported
                out.append({
                    "id": model,
                    "family": key,
                    "engine": fam["engine"],
                    "aliases": fam["aliases"],
                    "resident": fam["resident"],
                    "unit": fam["unit"],
                })
        return {"data": out, "active_family": status["active_family"]}


def _make_handler(disp: Dispatcher):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        # helpers
        def _body(self) -> bytes:
            n = int(self.headers.get("Content-Length", 0) or 0)
            return self.rfile.read(n) if n else b""

        def _json(self, code: int, obj: dict):
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authorized(self) -> bool:
            """The key is accepted in Authorization and as `key` in the query, so a link from a dashboard opens by itself.

            Both comparisons are constant-time. A query key stays in browser history and proxy logs, so the page
            removes it from the address bar at once (history.replaceState).
            """
            if disp.front_token is None:
                return True
            import hmac
            from urllib.parse import parse_qs, urlsplit

            header = self.headers.get("Authorization", "")
            values = parse_qs(urlsplit(self.path).query).get("key") or []
            # the header and the query are two separate paths and both are checked: a forged key in the query must not
            # override a correct Authorization (and vice versa)
            checks = [hmac.compare_digest(header[len("Bearer "):], disp.front_token)] if header.startswith("Bearer ") else []
            if len(values) == 1:
                checks.append(hmac.compare_digest(values[0], disp.front_token))
            return bool(checks) and all(checks)

        def _route_control(self, body: bytes) -> bool:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html") and self.command == "GET":
                self._html()
                return True
            if path not in ("/dispatch/status", "/dispatch/switch", "/dispatch/models", "/dispatch/stop"):
                return False
            if not self._authorized():
                self._json(401, {"error": "unauthorized"})
                return True
            if path == "/dispatch/status":
                self._json(200, disp.status())
            elif path == "/dispatch/models":
                self._json(200, disp.inventory())
            elif path == "/dispatch/stop":
                disp.stop_all()
                self._json(200, {"stopped": True, "status": disp.status()})
            else:
                try:
                    family = json.loads(body or b"{}").get("family")
                    if not family:
                        raise ValueError("family required")
                    disp.ensure(family)
                    self._json(200, {"switched_to": family, "status": disp.status()})
                except Exception as e:
                    self._json(400, {"error": str(e)})
            return True

        def _html(self):
            from urllib.parse import parse_qs, urlsplit

            values = parse_qs(urlsplit(self.path).query).get("key") or []
            token_in_url = len(values) == 1 and disp.front_token is not None and __import__("hmac").compare_digest(
                values[0], disp.front_token)
            data = web.render(disp.front_token if token_in_url else None)
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            # no caching: the page shows the GPU engine's state, and a stale picture misleads a decision to switch
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy",
                             "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                             "connect-src 'self'; base-uri 'none'; form-action 'none'")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        # proxying
        def _models_without_waking_the_gpu(self) -> bool:
            """GET /v1/models must never start an engine: control planes poll it, and a cold load is tens of GB.

            With a resident backend we proxy it and get the true live list. With nothing running we answer from
            the registry catalog, so the list is still useful, and mark it as declared rather than pretend.
            """
            if self.command != "GET" or self.path.split("?", 1)[0] != "/v1/models":
                return False
            active = disp.active
            if active is not None and active.alive():
                return False
            data = []
            for key, model in sorted(((row["family"], row["id"]) for row in disp.inventory()["data"])):
                spec = disp.families.get(key, {})
                data.append({"id": model, "object": "model", "engine": spec.get("engine", key),
                             "family": key, "status": "declared"})
            self._json(200, {"object": "list", "data": data, "active_family": None,
                              "note": "no engine is running; the list is from the registry, /v1/models does not start one"})
            return True

        def _proxy(self, body: bytes):
            if not self._authorized():
                self._json(401, {"error": "unauthorized"})
                return
            if self._models_without_waking_the_gpu():
                return
            model = None
            if body and "application/json" in (self.headers.get("Content-Type") or ""):
                try:
                    model = json.loads(body).get("model")
                except Exception:
                    model = None
            family = disp.family_for_model(model)
            try:
                backend = disp.ensure(family)
            except Exception as e:
                self._json(503, {"error": f"backend {family!r} not available: {e}"})
                return
            self._forward(backend, body)

        def _forward(self, backend: Backend, body: bytes):
            try:
                conn = http.client.HTTPConnection("127.0.0.1", backend.port, timeout=600)
                fwd = {k: v for k, v in self.headers.items() if k.lower() not in HOP_BY_HOP_REQ}
                fwd["Host"] = f"127.0.0.1:{backend.port}"
                token = backend.token()
                # the engine's internal key is substituted only when the client brought none: otherwise the front
                # would reveal the backend's key to anyone able to send requests to the front
                if token and not fwd.get("Authorization"):
                    fwd["Authorization"] = f"Bearer {token}"
                conn.request(self.command, self.path, body=body or None, headers=fwd)
                resp = conn.getresponse()
                self.send_response(resp.status)
                streaming = False
                for k, v in resp.getheaders():
                    low = k.lower()
                    if low in HOP_BY_HOP_RESP or (streaming and low == "content-length"):
                        continue
                    if low == "content-type" and "event-stream" in v.lower():
                        streaming = True
                    self.send_header(k, v)
                if streaming:
                    self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    if streaming:
                        self.wfile.write(f"{len(chunk):X}\r\n".encode() + chunk + b"\r\n")
                        self.wfile.flush()
                    else:
                        self.wfile.write(chunk)
                if streaming:
                    self.wfile.write(b"0\r\n\r\n")
                conn.close()
            except Exception as e:
                try:
                    self._json(502, {"error": f"proxy to {backend.key!r} failed: {e}"})
                except Exception:
                    pass

        def do_GET(self):
            if self._route_control(b""):
                return
            self._proxy(b"")

        def do_POST(self):
            body = self._body()
            if self._route_control(body):
                return
            self._proxy(body)

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="KeeFerence family dispatcher")
    ap.add_argument("--families", required=True)
    ap.add_argument("--port", type=int, default=None, help="front port (default: registry front_port)")
    ap.add_argument("--host", default="127.0.0.1",
                    help="front bind; default loopback. Non-loopback needs --allow-public and auth.")
    ap.add_argument("--allow-public", action="store_true")
    ap.add_argument("--token-file", default=None, help="require this bearer token on the front and /dispatch/*")
    ap.add_argument("--prewarm", default=None, help="family to load at start instead of on first request")
    a = ap.parse_args()

    reg, warnings = registry.load_checked(a.families)
    for w in warnings:
        print(f"[keeference] warning: {w}", flush=True)
    front_port = a.port or int(reg.get("front_port", 8180))
    if a.host not in registry.SAFE_BINDS and not a.allow_public:
        print("[keeference] refusing to bind a non-loopback front without --allow-public", flush=True)
        return 2
    token = registry.read_secret(a.token_file) if a.token_file else None
    if a.host not in registry.SAFE_BINDS and token is None:
        print("[keeference] refusing a public front without --token-file", flush=True)
        return 2
    if a.host not in registry.SAFE_BINDS:
        print(f"[keeference] WARNING: front bound to {a.host} - everyone on the LAN sees the page and can try a "
              "key; the API key is mandatory, keep the port behind a TLS proxy with an ACL", flush=True)

    disp = Dispatcher(reg, Path(a.families).resolve().parent / "logs", front_token=token)
    if a.prewarm:
        disp.ensure(a.prewarm)
    server = ThreadingHTTPServer((a.host, front_port), _make_handler(disp))
    print(f"[keeference] front {a.host}:{front_port}; families={list(disp.families)}; "
          f"default={disp.default_family}; auth={'yes' if token else 'none'}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        disp.stop_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
