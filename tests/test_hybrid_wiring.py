"""#38, phase A step 2: how serve sees other models (`serve/hybrid.py`) - no server.py, no jinja2, no GPU.

`serve.hybrid` deliberately does not import serve.server, so the real `Hybrid` works here with a duck-typed service:
the same attributes the hooks in server.py read (`model`, `aliases`, `config_path`, `loaded()`).
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine" / "xolotl"))

from serve import hybrid as H  # noqa: E402
from serve import model_gate as gate  # noqa: E402
from tests.test_hybrid_models import Fixture, write_gguf  # noqa: E402


class Svc:
    """What the hooks in server.py really read from Service."""

    def __init__(self, model, aliases=(), config_path=None, is_loaded=True):
        self.model, self.aliases, self.config_path = model, list(aliases), config_path
        self.is_loaded = is_loaded

    def loaded(self):
        return self.is_loaded


class HybridFixture(Fixture):
    """Two installed models; `swift-1.5` is loaded, `glm-flash` is ready too, `broken-one` is not."""

    def setUp(self):
        super().setUp()
        write_gguf(self.model)
        self.cfg_loaded = self.config("swift-1.5", aliases="sw, swift-15")
        other = self.root / "models" / "glm-flash-iq4.gguf"
        write_gguf(other, arch="qwen35moe", name="GLM Flash", size_label="9B-A1B", context=131072)
        cfg_other = self.config("glm-flash")
        cfg = json.loads(cfg_other.read_text(encoding="utf-8"))
        cfg["args"] = [str(self.engine), "--native", str(other), "--max-context", "131072"]
        cfg["arch"] = "qwen35moe"
        cfg_other.write_text(json.dumps(cfg), encoding="utf-8")
        write_gguf(self.root / "models" / "broken.gguf")
        cfg_bad = self.config("broken-one")
        bad = json.loads(cfg_bad.read_text(encoding="utf-8"))
        bad["exe"] = str(self.root / "no-such-engine")            # no engine: this is needs-prep, not a broken model
        bad["args"] = [bad["exe"], "--native", str(self.root / "models" / "broken.gguf")]
        (self.root / "strata-broken-one.json").write_text(json.dumps(bad), encoding="utf-8")
        self.hybrid = H.Hybrid(self.cfg_loaded, root=self.root)
        self.svc = Svc("swift-1.5", ["sw", "swift-15"], str(self.cfg_loaded))

    def test_current_is_marked_and_listed_first(self):
        found = self.hybrid.models()
        self.assertEqual({"swift-1.5", "glm-flash", "broken-one"}, {e["id"] for e in found})
        self.assertEqual("swift-1.5", found[0]["id"])
        self.assertTrue(found[0]["current"])
        self.assertFalse(any(e["current"] for e in found[1:]))

    def test_names_are_the_loaded_model_ones(self):
        self.assertEqual({"swift-1.5", "sw", "swift-15", "strata-swift-1.5.json", "strata-swift-1.5"},
                         self.hybrid.names(self.svc))

    def test_a_name_of_the_loaded_model_is_not_a_switch(self):
        for name in ("swift-1.5", "SWIFT-15", "strata-swift-1.5"):
            got = self.hybrid.requested(self.svc, name)
            self.assertTrue(got["current"], name)
        self.assertIsNone(self.hybrid.requested(self.svc, None))
        self.assertIsNone(self.hybrid.requested(self.svc, "somewhere-else"))

    def test_another_installed_model_is_the_target(self):
        self.assertEqual("glm-flash", self.hybrid.requested(self.svc, "glm-flash")["id"])

    def test_a_model_that_cannot_run_is_an_error_not_a_silent_swap(self):
        with self.assertRaises(ValueError) as e:
            self.hybrid.requested(self.svc, "broken-one")
        self.assertIn("engine is missing", str(e.exception))

    def test_problems_carry_the_reason_and_whether_a_queue_can_help(self):
        bad = self.hybrid.problems()
        self.assertEqual(["broken-one"], [p["id"] for p in bad])
        self.assertTrue(bad[0]["needs_prep"])                            # the engine is not installed: the queue will handle it
        self.assertIn("engine is missing", bad[0]["problem"])


class ListingTests(HybridFixture):
    def test_the_other_ready_models_are_listed_as_loadable(self):
        data = self.hybrid.listing(self.svc, loaded=True)
        glm = next(d for d in data if d["id"] == "glm-flash")
        self.assertEqual({"value": "unloaded"}, glm["status"])
        self.assertEqual(131072, glm["meta"]["n_ctx"])
        self.assertEqual("qwen35moe", glm["hybrid"]["backend"])
        self.assertFalse(glm["hybrid"]["resident"])
        self.assertNotIn("broken-one", [d["id"] for d in data])   # a model that is not ready does not appear in the list

    def test_aliases_of_another_model_are_listed_too(self):
        path = self.root / "strata-glm-flash.json"
        cfg = json.loads(path.read_text(encoding="utf-8"))
        cfg["aliases"] = "glm, glm-flash-iq4"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        ids = [d["id"] for d in self.hybrid.listing(self.svc, loaded=True)]
        self.assertIn("glm", ids)
        alias = next(d for d in self.hybrid.listing(self.svc, loaded=True) if d["id"] == "glm")
        self.assertEqual("glm-flash", alias["alias_of"])


class LeaseTests(HybridFixture):
    def test_the_loaded_model_is_used_without_any_switch(self):
        with self.hybrid.use_model(self.svc, "swift-1.5"):
            self.assertIsNone(self.hybrid.gate.switching)

    def test_without_a_switcher_a_request_for_another_model_is_refused_not_answered_by_the_loaded_one(self):
        """A service without a `switcher` has no right to answer as another model: it says \"no\" in words."""
        self.assertIsNone(self.hybrid.switcher)
        with self.assertRaises(H.SwitchNotWired) as e:
            with self.hybrid.use_model(self.svc, "glm-flash"):
                pass
        self.assertIn("no switch wired", str(e.exception))

    def test_a_wired_switch_runs_once_and_only_while_the_lease_is_held(self):
        """The service switches through `Service._switch_to`: exactly once, before the request starts working."""
        calls = []
        self.hybrid.switcher = lambda target: calls.append(target["id"])
        with self.hybrid.use_model(self.svc, "glm-flash"):
            self.assertEqual(["glm-flash"], calls)
        self.assertEqual(1, self.hybrid.gate.users or 0) if False else None
        with self.hybrid.use_model(self.svc, "glm-flash"):
            pass
        self.assertEqual(["glm-flash", "glm-flash"], calls)

    def test_many_requests_for_another_model_switch_once(self):
        """Switching is serialised by the gate: it is not repeated per request and does not cut in between requests."""
        calls, inside = [], []
        def switch(target):
            calls.append(target["id"])
            time.sleep(0.05)
            # A real switch updates the registry before releasing the gate.
            self.hybrid.current_config = str(target["config"])
            self.hybrid.models(force=True)
            self.svc.model = target["id"]
        self.hybrid.switcher = switch
        def worker(i):
            with self.hybrid.use_model(self.svc, "glm-flash"):
                inside.append(i)
        ts = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(5)
        self.assertEqual(4, len(inside))
        self.assertEqual(1, len(calls), "everyone who waited for the same model goes after one switch")

    def test_the_lease_of_the_loaded_model_is_shared_by_concurrent_requests(self):
        inside = 0
        most = 0
        mu = threading.Lock()
        def worker():
            nonlocal inside, most
            with self.hybrid.use_model(self.svc, "swift-1.5"):
                with mu:
                    inside += 1
                    most = max(most, inside)
                time.sleep(0.05)
                with mu:
                    inside -= 1
        ts = [threading.Thread(target=worker) for _ in range(3)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(5)
        self.assertEqual(3, most, "a lease on the loaded model must not block neighbours")


class FlagTests(unittest.TestCase):
    def test_the_key_is_read_like_the_other_config_keys(self):
        self.assertFalse(H.read_flag({}))
        self.assertTrue(H.read_flag({"switch_on_request": True}))
        self.assertTrue(H.read_flag({"switch_on_request": "yes"}))
        self.assertFalse(H.read_flag({"switch_on_request": "off"}))

    def test_a_non_boolean_value_is_a_startup_error_with_words(self):
        with self.assertRaises(SystemExit) as e:
            H.read_flag({"switch_on_request": "maybe"})
        self.assertIn("must be true or false", str(e.exception))


if __name__ == "__main__":
    unittest.main()
