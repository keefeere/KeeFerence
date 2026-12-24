#!/usr/bin/env python3
"""Fail when a tracked file of our own carries something AGENTS.md forbids in this public repository.

Checked: every tracked text file outside the vendored engine, plus the files we added or changed inside it that are
listed in OWN_VENDORED. Not a secret scanner; it catches the mistakes this project has actually made.
"""
import re
import subprocess
import sys

CYRILLIC_OK = ("bench/quality/",)                       # deliberate Ukrainian benchmark items
SYNTHETIC = ("bench/quality/tasks/",)                   # made-up addresses and paths inside benchmark tasks
OWN_VENDORED = ("engine/xolotl/serve/strata_ui.py", "engine/xolotl/serve/models.py", "engine/xolotl/serve/hybrid.py",
                "engine/xolotl/serve/model_gate.py", "engine/xolotl/serve/live_calibration.py",
                "engine/xolotl/serve/loop_guard.py", "engine/xolotl/serve/qwen4.py", "engine/xolotl/serve/engine_log.py",
                "engine/xolotl/serve/inkling_compat.py", "engine/xolotl/serve/web/models-ui.js",
                "engine/xolotl/tools/keeference_fetch.py")
SELF = ".github/scripts/check_public.py"

CYRILLIC = re.compile(r"[\u0400-\u052F]")
RULES = [
    ("home path", re.compile(r"(?:/var/home/|/home/|/Users/|C:\\Users\\)(?!you\b|u\b|user\b|me\b|\$|\{|<)[A-Za-z][\w.-]*")),
    ("private address", re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b")),
    ("e-mail address", re.compile(r"\b[\w.+-]+@(?!example\.|[\w.-]*\.example\b)[\w-]+(?:\.[\w-]+)*\.(?:com|net|org|me|ua|io|dev|ai)\b")),
    ("token", re.compile(r"\b(?:hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|AKIA[0-9A-Z]{16})\b|-----BEGIN [A-Z ]*PRIVATE KEY")),
    ("note metadata", re.compile(r"^(?:session_id|agent_id|harness_id):\s")),
]


def main() -> int:
    files = subprocess.run(["git", "ls-files", "-z"], capture_output=True, check=True).stdout.decode().split("\0")
    bad = 0
    for path in filter(None, files):
        if path == SELF or (path.startswith("engine/xolotl/") and path not in OWN_VENDORED):
            continue
        try:
            raw = open(path, "rb").read()
        except OSError:
            continue
        if b"\0" in raw[:8000]:
            continue
        for number, line in enumerate(raw.decode("utf-8", "replace").split("\n"), 1):
            found = [name for name, rule in RULES if rule.search(line)
                     and not (path.startswith(SYNTHETIC) and name in ("home path", "private address"))]
            if CYRILLIC.search(line) and not path.startswith(CYRILLIC_OK):
                found.append("Cyrillic text")
            for name in found:
                bad += 1
                print(f"{path}:{number}: {name}: {line.strip()[:140]}")
    if bad:
        print(f"\n{bad} finding(s). See AGENTS.md: this repository is public.", file=sys.stderr)
        return 1
    print("check_public: clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())
