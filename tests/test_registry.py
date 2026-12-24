"""Registry validation and argv rendering. Run: python3 -m unittest discover -s tests"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from keeference import registry  # noqa: E402

BASE = {
    "front_port": 8180,
    "backend_host": "127.0.0.1",
    "default_family": "x",
    "families": {
        "x": {
            "id": "x",
            "engine": "engine-x",
            "argv": ["run.sh", "--config", "{config}", "--port", "{port}"],
            "config": "/tmp/x.json",
            "port": 8191,
            "aliases": ["x", "xxx"],
        }
    },
}


class RegistryTest(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(registry.validate(copy.deepcopy(BASE))["default_family"], "x")

    def test_missing_field(self):
        bad = copy.deepcopy(BASE)
        del bad["families"]["x"]["argv"]
        with self.assertRaises(registry.RegistryError):
            registry.validate(bad)

    def test_key_must_match_id(self):
        bad = copy.deepcopy(BASE)
        bad["families"]["x"]["id"] = "other"
        with self.assertRaises(registry.RegistryError):
            registry.validate(bad)

    def test_backend_port_collides_with_front(self):
        bad = copy.deepcopy(BASE)
        bad["families"]["x"]["port"] = 8180
        with self.assertRaises(registry.RegistryError):
            registry.validate(bad)

    def test_two_families_same_port(self):
        bad = copy.deepcopy(BASE)
        bad["families"]["y"] = dict(bad["families"]["x"], id="y")
        with self.assertRaises(registry.RegistryError):
            registry.validate(bad)

    def test_unknown_placeholder(self):
        bad = copy.deepcopy(BASE)
        bad["families"]["x"]["argv"].append("{mystery}")
        with self.assertRaises(registry.RegistryError):
            registry.validate(bad)

    def test_declared_vars_are_allowed(self):
        good = copy.deepcopy(BASE)
        good["families"]["x"]["vars"] = {"ctx": "8192"}
        good["families"]["x"]["argv"].append("{ctx}")
        registry.validate(good)
        self.assertIn("8192", registry.render_argv(good["families"]["x"], 8191))

    def test_no_port_in_argv_is_rejected(self):
        bad = copy.deepcopy(BASE)
        bad["families"]["x"]["argv"] = ["run.sh", "--config", "{config}"]
        with self.assertRaises(registry.RegistryError):
            registry.validate(bad)

    def test_non_loopback_backend_host_rejected(self):
        bad = copy.deepcopy(BASE)
        bad["backend_host"] = "0.0.0.0"
        with self.assertRaises(registry.RegistryError):
            registry.validate(bad)

    def test_unknown_default_family(self):
        bad = copy.deepcopy(BASE)
        bad["default_family"] = "ghost"
        with self.assertRaises(registry.RegistryError):
            registry.validate(bad)

    def test_render_argv_expands_paths(self):
        spec = copy.deepcopy(BASE["families"]["x"])
        spec["config"] = "~/x.json"
        argv = registry.render_argv(spec, 9999)
        self.assertNotIn("{config}", argv)
        self.assertFalse(any(a.startswith("~") for a in argv))
        self.assertIn("9999", argv)

    def test_load_reports_bad_json(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "families.json")
            p.write_text("{not json", encoding="utf-8")
            with self.assertRaises(registry.RegistryError):
                registry.load(p)

    def test_load_checked_rejects_lan_config(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d, "x.json")
            cfg.write_text(json.dumps({"host": "0.0.0.0", "port": 8191}), encoding="utf-8")
            reg = copy.deepcopy(BASE)
            reg["families"]["x"]["config"] = str(cfg)
            with self.assertRaises(registry.RegistryError):
                registry.check_configs(reg)

    def test_load_checked_passes_loopback_config_and_warns_on_port(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d, "x.json")
            cfg.write_text(json.dumps({"host": "127.0.0.1", "port": 1234}), encoding="utf-8")
            reg = copy.deepcopy(BASE)
            reg["families"]["x"]["config"] = str(cfg)
            warnings = registry.check_configs(reg)
            self.assertEqual(len(warnings), 1)
            self.assertIn("port", warnings[0])

    def test_missing_config_file_is_an_error_with_hint(self):
        reg = copy.deepcopy(BASE)
        reg["families"]["x"]["config"] = "/nonexistent/x.json"
        with self.assertRaises(registry.RegistryError) as ctx:
            registry.check_configs(reg)
        self.assertIn("derive", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
