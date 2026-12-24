"""serve/hybrid.py - #38: the model list a multi-model serve answers from, and who may switch it.

`serve/models.py` is the registry (what is installed, what is wrong with it), `serve/model_gate.py` is the
switch (one model in memory, requests queued behind a switch). This module is the small piece serve wires
them to: which registry entry is the loaded one, what a request's `model` names, and what `/v1/models`
answers when the server is a hybrid.

It imports nothing from serve, so it is testable without the server's dependencies; serve hands it the few
attributes it reads (`model`, `aliases`, `config_path`, `loaded()`).
"""
from __future__ import annotations

import contextlib
import threading
import time
from pathlib import Path

from serve import model_gate as gate
from serve import models as registry


class SwitchNotWired(RuntimeError):
    """The request named another installed model, and this build cannot switch yet.

    `serve/models.py` and `serve/model_gate.py` are ported, but starting another model in place of the
    loaded one needs serve's own launch (PolyStrata factored it into `start_model()`; Xolotl keeps it inline
    in `main()`). Until that lands, a switch is refused here, in words, instead of pretending or of loading
    the model the request did not ask for.
    """


def config_key(entry: dict | None):
    """What identifies a model across the gate: its run config and the version of it that was read."""
    if not entry:
        return None
    try:
        return (str(entry["config"]), Path(entry["config"]).stat().st_mtime_ns)
    except OSError:
        return (str(entry.get("config")), None)


class Hybrid:
    """The hybrid state of one serve: the installed models, which of them is loaded, and the switch gate."""

    def __init__(self, current_config: str | None = None, *, root=None, refresh_s: float = 5.0, switcher=None):
        """`switcher(target)` starts another installed model in place of the loaded one; serve wires its own
        `Service._switch_to` here.  Without it the hybrid still lists the installed models and queues requests,
        but a request for another model is refused (`SwitchNotWired`) instead of being answered by the loaded one."""
        self.root = Path(root) if root else None
        self.switcher = switcher
        self.current_config = str(current_config) if current_config else None
        self._cache: list[dict] | None = None
        self._at = 0.0
        self.refresh_s = refresh_s
        self.gate = gate.ModelGate(lambda: config_key(self.current_entry()))

    # --------------------------------------------------------------- the list
    def refresh(self) -> list[dict]:
        entries = registry.discover(self.root)
        for e in entries:
            e["current"] = (self.current_config is not None and Path(e["config"]) == Path(self.current_config))
        self._cache = entries
        return entries

    def models(self, *, force: bool = False) -> list[dict]:
        """The installed models, the loaded one first; the registry is re-read at most every `refresh_s`."""
        if force or self._cache is None or (time.monotonic() - self._at) >= self.refresh_s:
            self._cache = self.refresh()
            self._at = time.monotonic()
        return sorted(self._cache, key=lambda e: (not e["current"], e["id"]))

    def current_entry(self) -> dict | None:
        return next((e for e in self.models() if e["current"]), None)

    def names(self, svc) -> set[str]:
        """Every name the loaded model answers to: its id, its aliases, its config's name."""
        names = {str(svc.model)} if svc.model else set()
        names.update(svc.aliases or ())
        if self.current_config:
            p = Path(self.current_config)
            names.update({p.name, p.stem})
        return names

    def find(self, name) -> dict | None:
        return registry.resolve(self.models(), name)

    def requested(self, svc, name) -> dict | None:
        """The installed model a request's `model` names, or None when it means the loaded one.

        Exact match only (a name, an alias or a config file's name): a client must not start a switch with a
        name that only looks like one. ValueError when the model exists but cannot run - answering with a
        different model would be worse than answering with an error.
        """
        if not isinstance(name, str):
            return None
        if name in self.names(svc):
            return self.current_entry()
        target = self.find(name)
        if target is not None and target["status"] == "unavailable" and not target["current"]:
            raise ValueError(f"{target['id']} cannot be loaded: {target['problem']}")
        if target is not None and target["current"]:
            return self.current_entry()
        return target

    # --------------------------------------------------------------- the request's lease
    @contextlib.contextmanager
    def use_model(self, svc, name, cancel: threading.Event | None = None):
        """Hold the model a request runs on for the whole request; switch first when it names another one."""
        target = self.requested(svc, name)
        key = config_key(target) if target is not None else self.gate.ANY

        def switch():
            if self.switcher is None:
                raise SwitchNotWired(
                    f"{target['id']} is installed but is not the loaded model, and this serve has no switch wired "
                    f"(serve() sets hybrid.switcher = svc._switch_to when \"switch_on_request\" is on)")
            self.switcher(target)

        try:
            with self.gate.use(key, switch, cancel):
                yield
        except gate.Cancelled:
            raise ClientLeft() from None

    def switch_model(self, svc, name: str) -> dict:
        """Switch to the installed model `name` once running requests finish (up to svc.switch_wait_s)."""
        models = self.models(force=True)
        target = registry.find(models, name)
        if target is None:
            raise KeyError(name)
        if target["current"]:
            svc.load()
            return {**target, "status": "loaded"}
        if target["status"] == "unavailable":
            raise ValueError(f"{target['id']} cannot be loaded: {target['problem']}")

        def switch():
            if self.switcher is None:
                raise SwitchNotWired(
                    f"{target['id']} is installed but is not the loaded model, and this serve has no switch wired "
                    f"(serve() sets hybrid.switcher = svc._switch_to when \"switch_on_request\" is on)")
            self.switcher(target)

        wait_s = getattr(svc, "switch_wait_s", 30.0)
        with self.gate.use(config_key(target), switch, timeout=wait_s):
            pass
        return next((e for e in self.models(force=True) if e["current"]),
                    {**target, "status": "loaded", "current": True})

    # --------------------------------------------------------------- /v1/models
    def listing(self, svc, loaded: bool) -> list[dict]:
        """The extra `/v1/models` entries: every other installed model that can run, as llama-server's router
        lists models it will load on use."""
        data: list[dict] = []
        for e in self.models():
            if e["current"] or e["status"] == "unavailable":
                continue
            loading = (self.gate.switching == config_key(e))
            entry = {"id": e["id"], "object": "model",
                     "status": {"value": "loading" if loading else "unloaded"},
                     "hybrid": {"backend": e["backend"], "quantization": e["quantization"],
                                "config": e["config"],
                                **({"params": {"total": e["params_total"], "active": e["params_active"]}}
                                   if e["params_total"] else {}),
                                **({"vram_gb": e["vram_gb"]} if e["vram_gb"] else {}),
                                **({"file_gb": e["ram_gb"]} if e["ram_gb"] else {}),
                                "mtp": e["mtp"], "mtp_known": True,
                                "resident": False, "loading": loading},
                     "architecture": {"input_modalities": ["text", "image"] if e["multimodal"] else ["text"],
                                      "output_modalities": ["text"]}}
            if e["context"]:
                entry["meta"] = {"n_ctx": e["context"]}
            names = [a for a in e["aliases"] if a != e["id"]]
            if names:
                entry["aliases"] = names
            data += [entry, *({**entry, "id": x, "alias_of": e["id"]} for x in names)]
        return data

    def problems(self) -> list[dict]:
        """The models that are configured but cannot run, with the reason: for the Models screen and for a log."""
        return [{"id": e["id"], "problem": e["problem"], "needs_prep": e["needs_prep"], "config": e["config"]}
                for e in self.models() if e["status"] == "unavailable"]


class ClientLeft(ConnectionError):
    """The client hung up while it waited for its model."""


def read_flag(cfg: dict, overrides: dict | None = None) -> bool:
    """`switch_on_request` as serve reads the rest of its config keys: the command line wins, then the file."""
    value = (overrides or {}).get("switch_on_request", cfg.get("switch_on_request", False))
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("1", "true", "yes", "on"):
            value = True
        elif low in ("0", "false", "no", "off"):
            value = False
    if not isinstance(value, bool):
        raise SystemExit(f'[strata] config "switch_on_request" must be true or false, not {value!r}')
    return value
