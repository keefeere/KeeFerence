"""Bounded, private stderr capture for KeeFerence's inference engine."""
from __future__ import annotations

import logging
import logging.handlers
import os
from pathlib import Path
import threading


class _PrivateRotatingHandler(logging.handlers.RotatingFileHandler):
    def _open(self):
        fd = os.open(self.baseFilename, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
        return os.fdopen(fd, "a", encoding="utf-8")


class RotatingEngineLog:
    """Drain the child's stderr continuously, rotating without renaming an open child fd."""
    def __init__(self, path: str, max_bytes: int = 10 * 1024 * 1024, backups: int = 3):
        self.path = str(path)
        Path(path).parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Explicitly private even if a non-systemd launch has a permissive umask.
        fd = os.open(path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
        os.close(fd)
        self.handler = _PrivateRotatingHandler(path, maxBytes=max_bytes, backupCount=backups,
                                                             encoding="utf-8", delay=False)
        self.thread = None

    def write(self, text):
        for line in text.splitlines():
            self.handler.emit(logging.LogRecord("engine", logging.INFO, "", 0, "%s", (line,), None))

    def flush(self):
        self.handler.flush()

    def follow(self, pipe):
        def drain():
            try:
                while True:
                    chunk = pipe.readline(65536)
                    if not chunk:
                        break
                    self.write(chunk)
            finally:
                pipe.close()
        self.thread = threading.Thread(target=drain, daemon=True, name="engine-stderr")
        self.thread.start()

    def close(self):
        if self.thread:
            self.thread.join(timeout=5)
        self.handler.close()
