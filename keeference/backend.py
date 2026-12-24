"""One resident backend: launch, readiness, model discovery, shutdown.

Backends are the untouched engines (Xolotl, PolyStrata/Strata, vanilla llama.cpp, ...). KeeFerence only supervises
them, pins them to loopback and proxies one front port to whichever family is active.
"""
from __future__ import annotations

import http.client
import json
import os
import signal
import subprocess
import time
from pathlib import Path

from . import registry

MAX_REPLY = 1024 * 1024


class Backend:
    def __init__(self, key: str, spec: dict, log_dir: Path):
        self.key = key
        self.spec = spec
        self.port = int(spec["port"])
        self.proc: subprocess.Popen | None = None
        self.log_path = log_dir / f"backend-{key}.log"
        self._log = None

    # ---- launch / stop ---------------------------------------------------------------

    def _env(self) -> dict:
        env = dict(os.environ)
        env.pop("http_proxy", None)
        env.pop("https_proxy", None)
        for d in self.spec.get("lib_dirs", []):
            path = str(registry.expand(d))
            env["LD_LIBRARY_PATH"] = path + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        for var, key_file in (self.spec.get("key_files") or {}).items():
            env[var] = registry.read_secret(key_file)
        for var, value in (self.spec.get("env") or {}).items():
            env[var] = str(value)
        return env

    def start(self) -> None:
        argv = registry.render_argv(self.spec, self.port)
        cwd = registry.expand(self.spec.get("cwd", "."))
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.log_path.open("ab", buffering=0)
        print(f"[keeference] starting {self.key} ({self.spec['engine']}) on 127.0.0.1:{self.port}", flush=True)
        self.proc = subprocess.Popen(
            argv, cwd=str(cwd), env=self._env(), stdout=self._log, stderr=self._log, stdin=subprocess.DEVNULL,
            start_new_session=True,  # engines spawn workers; a process group is what lets us free the GPU for real
        )

    def stop(self, timeout: float = 90.0) -> None:
        if self.proc is None:
            return
        pid = self.proc.pid
        print(f"[keeference] stopping {self.key} (pid {pid}) to free the GPU", flush=True)

        def signal_group(sig):
            try:
                os.killpg(os.getpgid(pid), sig)
            except ProcessLookupError:
                pass
            except OSError:
                (self.proc.terminate if sig == signal.SIGTERM else self.proc.kill)()

        try:
            signal_group(signal.SIGTERM)
            try:
                self.proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                signal_group(signal.SIGKILL)
                self.proc.wait(timeout=timeout)
        except Exception as e:  # a dead child must not strand the supervisor
            print(f"[keeference] stop error for {self.key}: {e}", flush=True)
        finally:
            if self._log is not None:
                try:
                    self._log.close()
                except Exception:
                    pass
                self._log = None
            self.proc = None

    # ---- health / readiness ----------------------------------------------------------

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _get(self, path: str, timeout: float, token: str | None = None) -> tuple[int, bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        headers = {"Accept": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        try:
            conn.request("GET", path, headers=headers)
            resp = conn.getresponse()
            return resp.status, resp.read(MAX_REPLY + 1)
        finally:
            conn.close()

    def token(self) -> str | None:
        kf = self.spec.get("key_file")
        return registry.read_secret(kf) if kf else None

    def healthy(self) -> bool:
        path = self.spec.get("health_path", "/health")
        try:
            status, _ = self._get(path, timeout=3.0, token=self.token() if self.spec.get("health_auth") else None)
            return status == 200
        except Exception:
            return False

    def wait_ready(self, overall_timeout: float | None = None) -> bool:
        """A cold load of tens of GB takes minutes; poll health, but give up if the child dies."""
        overall = overall_timeout if overall_timeout is not None else float(self.spec.get("ready_timeout", 1800))
        t0 = time.time()
        while time.time() - t0 < overall:
            if not self.alive():
                print(f"[keeference] {self.key} exited during load (see {self.log_path})", flush=True)
                return False
            if self.healthy():
                print(f"[keeference] {self.key} ready after {time.time() - t0:.0f}s", flush=True)
                return True
            time.sleep(1.0)
        return False

    # ---- model discovery -------------------------------------------------------------

    def models(self) -> list[str]:
        """Model ids the backend reports. Absent endpoint is an empty list, not an error."""
        path = self.spec.get("models_path")
        if not path:
            return []
        try:
            status, raw = self._get(path, timeout=10.0, token=self.token())
        except Exception:
            return []
        if status != 200 or len(raw) > MAX_REPLY:
            return []
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return []
        items = data.get("data") if isinstance(data, dict) else data
        ids: list[str] = []
        if isinstance(items, list):
            for item in items:
                if isinstance(item, str):
                    ids.append(item)
                elif isinstance(item, dict) and isinstance(item.get("id"), str):
                    ids.append(item["id"])
        return ids
