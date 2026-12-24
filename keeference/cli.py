"""CLI: talk to a running front (status / models / switch) or run the dispatcher.

    python -m keeference.cli status
    python -m keeference.cli models
    python -m keeference.cli switch xolotl
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
from pathlib import Path

from . import registry


def _request(base: str, method: str, path: str, body: dict | None, token: str | None) -> dict:
    scheme, _, rest = base.partition("://")
    host, _, port = rest.partition(":")
    conn = http.client.HTTPConnection(host or "127.0.0.1", int(port or 8180), timeout=1800)
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    payload = json.dumps(body).encode() if body is not None else None
    if payload:
        headers["Content-Type"] = "application/json"
    conn.request(method, path, payload, headers)
    resp = conn.getresponse()
    raw = resp.read(4 * 1024 * 1024)
    conn.close()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = {"status": resp.status, "raw": raw[:200].decode("utf-8", "replace")}
    if resp.status >= 400 and isinstance(data, dict):
        data.setdefault("_http_status", resp.status)
    return data


def main() -> int:
    ap = argparse.ArgumentParser(description="KeeFerence control")
    ap.add_argument("--front", default=os.environ.get("KEEFERENCE_FRONT", "http://127.0.0.1:8180"))
    ap.add_argument("--token-file", default=os.environ.get("KEEFERENCE_TOKEN_FILE"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("models")
    sub.add_parser("stop")
    sw = sub.add_parser("switch")
    sw.add_argument("family")
    val = sub.add_parser("validate")
    val.add_argument("--families", required=True)
    a = ap.parse_args()

    if a.cmd == "validate":
        reg, warnings = registry.load_checked(a.families)
        for key, spec in reg["families"].items():
            rendered = " ".join(registry.render_argv(spec, int(spec["port"])))
            print(f"{key}: engine={spec['engine']} port={spec['port']} argv={rendered}")
        for w in warnings:
            print(f"warning: {w}")
        print(f"OK: {len(reg['families'])} families, front_port={reg.get('front_port', 8180)}")
        return 0

    token = registry.read_secret(a.token_file) if a.token_file else None
    routes = {
        "status": ("GET", "/dispatch/status", None),
        "models": ("GET", "/dispatch/models", None),
        "stop": ("POST", "/dispatch/stop", {}),
        "switch": ("POST", "/dispatch/switch", None),
    }
    method, path, body = routes[a.cmd]
    if a.cmd == "switch":
        body = {"family": a.family}
    out = _request(a.front, method, path, body, token)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 1 if "_http_status" in out else 0


if __name__ == "__main__":
    raise SystemExit(main())
