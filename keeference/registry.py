"""Registry of model families and the engine checkout that serves each one.

The registry is data, not code: `families.json` says which engine runs which family, how to launch it, how to
tell it is ready, and which aliases select it. Adding an engine means adding a JSON entry plus, only when the
launch is non-standard, an adapter name.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

PLACEHOLDER = re.compile(r"\{([a-zA-Z0-9_]+)\}")
RESERVED = {"port", "config", "cwd", "host"}
REQUIRED = ("id", "engine", "argv", "port", "aliases")
SAFE_BINDS = {"127.0.0.1", "::1", "localhost"}


class RegistryError(ValueError):
    pass


def expand(path: str) -> Path:
    return Path(path).expanduser()


def validate(registry: dict) -> dict:
    """Fail loudly on a registry that could half-start or expose a backend."""
    if not isinstance(registry, dict):
        raise RegistryError("registry must be a JSON object")
    families = registry.get("families")
    if not isinstance(families, dict) or not families:
        raise RegistryError("registry needs a non-empty 'families' object")

    front_port = int(registry.get("front_port", 8180))
    if not (1024 <= front_port <= 65535):
        raise RegistryError(f"front_port out of range: {front_port}")

    host = registry.get("backend_host", "127.0.0.1")
    if host not in SAFE_BINDS:
        raise RegistryError(f"backend_host must be loopback ({sorted(SAFE_BINDS)}), got {host!r}")

    seen_ports: dict[int, str] = {}
    for key, spec in families.items():
        if not isinstance(spec, dict):
            raise RegistryError(f"family {key!r} must be an object")
        for field in REQUIRED:
            if field not in spec:
                raise RegistryError(f"family {key!r} is missing {field!r}")
        if spec["id"] != key:
            raise RegistryError(f"family key {key!r} != spec id {spec['id']!r}")

        argv = spec["argv"]
        if not isinstance(argv, list) or not all(isinstance(a, str) for a in argv) or not argv:
            raise RegistryError(f"family {key!r}: argv must be a non-empty list of strings")

        port = int(spec["port"])
        if not (1024 <= port <= 65535):
            raise RegistryError(f"family {key!r}: port out of range: {port}")
        if port == front_port:
            raise RegistryError(f"family {key!r}: backend port collides with front_port")
        if port in seen_ports:
            raise RegistryError(f"family {key!r}: port {port} already used by {seen_ports[port]!r}")
        seen_ports[port] = key

        placeholders = {p for arg in argv for p in PLACEHOLDER.findall(arg)}
        unknown = placeholders - RESERVED - set(spec.get("vars", {}))
        if unknown:
            raise RegistryError(f"family {key!r}: unknown placeholders {sorted(unknown)}")
        if "{port}" not in argv and "--port" not in argv:
            raise RegistryError(f"family {key!r}: argv must carry the internal port via {{port}} or --port")

        if not isinstance(spec["aliases"], list) or not spec["aliases"]:
            raise RegistryError(f"family {key!r}: aliases must be a non-empty list")

    default = registry.get("default_family")
    if default and default not in families:
        raise RegistryError(f"default_family {default!r} is not a known family")

    return registry


def check_configs(reg: dict) -> list[str]:
    """Refuse to launch a backend whose own config would bind it to the LAN.

    The engines read `host` from their JSON config (Xolotl's live config is 0.0.0.0 for the panel). A backend that
    KeeFerence supervises must be loopback-only: the front is the only public surface, and /dispatch/* is part of
    it. Returns warnings for mismatches that are not security-relevant.
    """
    warnings: list[str] = []
    for key, spec in reg["families"].items():
        cfg_path = spec.get("config")
        if not cfg_path:
            continue
        p = expand(cfg_path)
        if not p.exists():
            raise RegistryError(
                f"family {key!r}: config {p} is missing; run `python -m keeference.derive --families <registry>` "
                "to generate a loopback copy from config_source"
            )
        try:
            cfg = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise RegistryError(f"family {key!r}: invalid JSON in {p}: {e}") from e
        if isinstance(cfg, dict):
            host = cfg.get("host")
            if host is not None and str(host) not in SAFE_BINDS:
                raise RegistryError(
                    f"family {key!r}: config {p} binds host={host!r}; a supervised backend must be loopback. "
                    "Derive a copy with `python -m keeference.derive` instead of launching this file."
                )
            port = cfg.get("port")
            if port is not None and int(port) != int(spec["port"]):
                warnings.append(f"family {key!r}: config port {port} differs from registry port {spec['port']} "
                                "(the registry port is what gets passed on the command line)")
    return warnings


def load(path: str | Path) -> dict:
    p = Path(path)
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise RegistryError(f"registry not found: {p}") from e
    except json.JSONDecodeError as e:
        raise RegistryError(f"invalid JSON in {p}: {e}") from e
    return validate(raw)


def load_checked(path: str | Path) -> tuple[dict, list[str]]:
    """load() plus the config/host safety pass. Returns (registry, warnings)."""
    reg = load(path)
    return reg, check_configs(reg)


def render_argv(spec: dict, port: int) -> list[str]:
    """Substitute {port}/{config}/{cwd}/{host} and declared vars into the launch argv."""
    values = {
        "port": str(port),
        "config": str(expand(spec["config"])) if "config" in spec else "",
        "cwd": str(expand(spec.get("cwd", "."))),
        "host": spec.get("bind", "127.0.0.1"),
    }
    values.update({k: str(v) for k, v in (spec.get("vars") or {}).items()})
    argv = [PLACEHOLDER.sub(lambda m: values.get(m.group(1), ""), arg) for arg in spec["argv"]]
    missing = [a for a in argv if PLACEHOLDER.search(a)]
    if missing:
        raise RegistryError(f"family {spec['id']!r}: unresolved placeholder in {missing}")
    return [a for a in argv if a != ""]


def read_secret(key_file: str) -> str:
    """Read a backend API key from a file. Never log the value; only its presence."""
    p = expand(key_file)
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        raise RegistryError(f"key file is empty: {p}")
    return text
