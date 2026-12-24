"""Deriving a loopback config copy, and the registry pass that refuses a LAN-bound engine."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from keeference import derive, registry  # noqa: E402

SOURCE_CONFIG = {
    "exe": "/opt/engine/strata",
    "args": ["--pack", "/data/pack", "--max-context", "262144"],
    "host": "0.0.0.0",
    "port": 9938,
    "model_name": "qwen-iq3_s",
}


class DeriveTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.TemporaryDirectory().name)
        self.tmp.mkdir(parents=True, exist_ok=True)
        self.src = self.tmp / "live.json"
        self.src.write_text(json.dumps(SOURCE_CONFIG), encoding="utf-8")
        self.derived = self.tmp / "generated" / "xolotl.json"
        self.reg = {
            "front_port": 8180,
            "backend_host": "127.0.0.1",
            "families": {
                "xolotl": {
                    "id": "xolotl", "engine": "xolotl", "port": 9939, "aliases": ["xol"],
                    "argv": ["python3", "serve.py", "--config", "{config}", "--port", "{port}"],
                    "config_source": str(self.src),
                    "config": str(self.derived),
                }
            },
        }

    def test_refuses_to_validate_before_deriving(self):
        with self.assertRaises(registry.RegistryError):
            registry.check_configs(self.reg)

    def test_derive_rewrites_host_and_port_only(self):
        msg = derive.derive_one("xolotl", self.reg["families"]["xolotl"], self.tmp / "generated", force=False)
        self.assertIn("wrote", msg)
        out = json.loads(self.derived.read_text(encoding="utf-8"))
        self.assertEqual(out["host"], "127.0.0.1")
        self.assertEqual(out["port"], 9939)
        self.assertEqual(out["args"], SOURCE_CONFIG["args"])
        self.assertEqual(out["exe"], SOURCE_CONFIG["exe"])
        self.assertEqual(out["model_name"], SOURCE_CONFIG["model_name"])
        registry.check_configs(self.reg)  # now it passes

    def test_derive_is_idempotent(self):
        derive.derive_one("xolotl", self.reg["families"]["xolotl"], self.tmp / "generated", force=False)
        first = self.derived.read_text(encoding="utf-8")
        msg = derive.derive_one("xolotl", self.reg["families"]["xolotl"], self.tmp / "generated", force=False)
        self.assertIn("already in sync", msg)
        self.assertEqual(first, self.derived.read_text(encoding="utf-8"))

    def test_cli_validate_reports_the_hint(self):
        regfile = self.tmp / "families.json"
        regfile.write_text(json.dumps(self.reg), encoding="utf-8")
        bad = subprocess.run([sys.executable, "-m", "keeference.cli", "validate", "--families", str(regfile)],
                             cwd=ROOT, capture_output=True, text=True)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("derive", bad.stderr + bad.stdout)

        ok = subprocess.run([sys.executable, "-m", "keeference.derive", "--families", str(regfile)],
                            cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
        good = subprocess.run([sys.executable, "-m", "keeference.cli", "validate", "--families", str(regfile)],
                              cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(good.returncode, 0, good.stdout + good.stderr)
        self.assertIn("1 families", good.stdout)


if __name__ == "__main__":
    unittest.main()
