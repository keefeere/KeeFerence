"""Derive a loopback-only engine config from the config the panel uses.

Live engine configs often bind `0.0.0.0` so the panel/LAN can reach them. KeeFerence does the exposing: the front
port is the only surface, backends stay on 127.0.0.1. So instead of editing the panel's config (and silently
changing the panel's behaviour) we write our own copy with `host` and `port` rewritten.

    python -m keeference.derive --families configs/families.example.json [--force]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import registry


def derive_one(key: str, spec: dict, out_root: Path, force: bool) -> str:
    src = spec.get("config_source")
    if not src:
        return f"{key}: no config_source, nothing to derive"
    dst = registry.expand(spec["config"]) if spec.get("config") else out_root / f"{key}.json"
    source = registry.expand(src)
    cfg = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise registry.RegistryError(f"family {key!r}: config_source {source} is not a JSON object")

    changes: dict[str, tuple] = {}
    if str(cfg.get("host", "")) != "127.0.0.1":
        changes["host"] = (cfg.get("host"), "127.0.0.1")
    cfg["host"] = "127.0.0.1"
    if int(cfg.get("port", -1)) != int(spec["port"]):
        changes["port"] = (cfg.get("port"), int(spec["port"]))
    cfg["port"] = int(spec["port"])

    if dst.exists() and not force:
        try:
            same = json.loads(dst.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            same = None
        if same == cfg:
            return f"{key}: {dst} already in sync"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = ", ".join(f"{k}: {o!r} -> {n!r}" for k, (o, n) in changes.items()) or "no host/port change needed"
    return f"{key}: wrote {dst} ({summary})"


def main() -> int:
    ap = argparse.ArgumentParser(description="derive loopback engine configs")
    ap.add_argument("--families", required=True)
    ap.add_argument("--force", action="store_true", help="overwrite an existing derived config even if identical")
    a = ap.parse_args()
    reg = registry.load(a.families)
    out_root = Path(a.families).resolve().parent / "generated"
    for key, spec in reg["families"].items():
        try:
            print(derive_one(key, spec, out_root, a.force))
        except Exception as e:  # one bad family should not hide the others
            print(f"{key}: ERROR {e}")
            return 1
    _, warnings = registry.load_checked(a.families)
    for w in warnings:
        print(f"warning: {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
