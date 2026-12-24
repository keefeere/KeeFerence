"""Real calibration flow with a deterministic CPU engine, no GPU required."""
from __future__ import annotations

import contextlib
import json
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine" / "xolotl"))
from serve import live_calibration as C
from tests import test_hybrid_strata_ui as fixtures


class Engine:
    batch = 0
    max_context = 4096
    info = {"pcie_frac": 0.55, "spec_min_p": 0.5}

    def __init__(self, different=False, fail=False):
        self.last = {}
        self.different, self.fail = different, fail

    def generate(self, ids, n, sampling, cancel):
        if self.fail:
            raise RuntimeError("engine died")
        tune = sampling["strata_tune"]
        fast = tune["pcie_frac"] == 0.9
        self.last = {"decode_ms": 1000 if fast else 2000, "prompt_ms": 10}
        for i in range(32):
            if cancel.is_set():
                break
            yield i + (1 if self.different and fast else 0)


class Service:
    def __init__(self, **kw):
        self.engine = Engine(**kw)
        self.fifo = threading.Lock()
        self.held = False

    @contextlib.contextmanager
    def use_model(self, name, cancel):
        self.held = True
        try:
            yield
        finally:
            self.held = False

    def encode_prompt(self, messages, tools, kw):
        assert self.held and self.fifo.locked()
        return [1, 2, 3]


class CalibrationTests(unittest.TestCase):
    def measure(self, svc=None, cancel=None):
        svc = svc or Service()
        return C.run(svc, "model", {"args": []}, {}, cancel or threading.Event(), lambda *a: None)

    def test_measures_confirms_and_selects_a_real_winner(self):
        svc = Service()
        r = self.measure(svc)
        self.assertTrue(r["applied"])
        self.assertEqual("0.9", r["settings"]["--pcie-frac"])
        self.assertEqual(16, r["before"])
        self.assertEqual(32, r["after"])
        self.assertIsNone(r["summary"]["quality_pass"])
        self.assertFalse(svc.fifo.locked())
        self.assertFalse(svc.held)
        self.assertEqual(14, len(r["trials"]))

    def test_changed_control_is_warmed_before_it_is_timed(self):
        svc = Service()
        calls = []
        real = svc.engine.generate

        def spy(ids, n, sampling, cancel):
            calls.append((n, dict(sampling["strata_tune"])))
            return real(ids, n, sampling, cancel)
        svc.engine.generate = spy
        r = self.measure(svc)
        self.assertEqual(14, len(r["trials"]))                       # warm-ups are not trials
        timed = [t for n, t in calls if n != C.WARM_TOKENS]
        warm = [i for i, (n, _) in enumerate(calls) if n == C.WARM_TOKENS]
        self.assertTrue(warm)
        for i in warm:                                                 # each warms the setting timed next
            self.assertEqual(calls[i][1], calls[i + 1][1])
            self.assertNotEqual(calls[i - 1][1], calls[i][1])
        self.assertEqual(len(timed), 14)

    def test_changed_output_cannot_win(self):
        r = self.measure(Service(different=True))
        self.assertFalse(r["applied"])
        self.assertEqual("0.55", r["settings"]["--pcie-frac"])
        self.assertTrue(any(t["status"] == "rejected" for t in r["trials"]))

    def test_cancel_and_engine_failure_release_both_locks(self):
        for fail in (False, True):
            svc = Service(fail=fail)
            cancel = threading.Event()
            if not fail:
                cancel.set()
            with self.assertRaises(RuntimeError):
                self.measure(svc, cancel)
            self.assertFalse(svc.fifo.locked())
            self.assertFalse(svc.held)

    def test_rejects_unimplemented_modes_and_invalid_budget(self):
        for b in ({"workload": "tools"}, {"memory_probe": True}, {"resume": True},
                  {"compare_speed": True}, {"budget_seconds": float("nan")},
                  {"budget_seconds": 0}, {"workload": "custom", "custom_prompt": ""}):
            with self.assertRaises(ValueError):
                C.validate_benchmark(b)

    def test_parallel_engine_is_not_measured(self):
        svc = Service()
        svc.engine.batch = 2
        with self.assertRaisesRegex(ValueError, "non-batched"):
            self.measure(svc)
        self.assertFalse(svc.fifo.locked())


class CalibrationRouteTests(unittest.TestCase):
    setUp = fixtures.ControllerTests.setUp

    def test_worker_persists_real_results_and_report(self):
        cfg = json.loads(self.cfg_a_path.read_text())
        cfg["arch"] = "qwen4exp"
        self.cfg_a_path.write_text(json.dumps(cfg))
        self.svc.engine = Engine()
        self.svc.fifo = threading.Lock()
        self.svc.use_model = lambda *a: contextlib.nullcontext()
        self.svc.encode_prompt = lambda *a: [1, 2, 3]
        self.ctrl._cal_running = "alpha"
        self.ctrl._cal_states["alpha"] = {}
        self.ctrl._run_calibration("alpha", self.cfg_a_path, {}, C.validate_benchmark({}), threading.Event())
        self.assertIsNone(self.ctrl._cal_running)
        self.assertNotIn("alpha", self.ctrl._cal_states)
        _, models = self.ctrl.handle_get("/v1/strata/models")
        cal = next(c for c in models["data"] if c["name"] == "alpha")["calibration"]
        self.assertEqual(32, cal["after"])
        self.assertEqual(14, len(cal["experiment"]["trials"]))
        code, report = self.ctrl.handle_post("/v1/strata/models/calibrate/report", {"name": "alpha"})
        self.assertEqual(200, code)
        self.assertIn("KeeFerence calibration", report["report"])
        self.assertIn("--pcie-frac", json.loads(self.cfg_a_path.read_text())["args"])

    def test_attempt_without_change_keeps_saved_calibration(self):
        cfg = json.loads(self.cfg_a_path.read_text())
        base = {"before": 10.0, "after": 20.0, "applied": True, "outcome": "applied", "notes": [], "workload": "coding"}
        self.ctrl._record_calibration("alpha", cfg, cfg, base, ["embedded_mtp=on"])
        attempt = {**base, "before": 19.0, "after": 19.0, "applied": False, "outcome": "benchmark_complete",
                   "workload": "long_context"}
        self.ctrl._record_calibration("alpha", cfg, cfg, attempt, [])
        _, models = self.ctrl.handle_get("/v1/strata/models")
        cal = next(c for c in models["data"] if c["name"] == "alpha")["calibration"]
        self.assertEqual((10.0, 20.0, ["embedded_mtp=on"]), (cal["before"], cal["after"], cal["args"]))
        self.assertEqual("benchmark_complete", cal["latest_attempt"]["outcome"])
        self.assertEqual("long_context", cal["experiment"]["workload"])
        changed = {**cfg, "args": list(cfg.get("args", [])) + ["--no-draft"]}
        self.ctrl._record_calibration("alpha", changed, changed, attempt, [])
        _, models = self.ctrl.handle_get("/v1/strata/models")
        cal = next(c for c in models["data"] if c["name"] == "alpha")["calibration"]
        self.assertEqual(19.0, cal["after"])                          # the old one no longer matches the card
        self.assertIsNone(cal["latest_attempt"])

    def test_start_returns_async_status_and_duplicate_is_busy(self):
        from serve import strata_ui as UI
        with patch.object(UI.threading, "Thread") as thread:
            code, body = self.ctrl.handle_post("/v1/strata/models/calibrate", {"name": "alpha"})
        self.assertEqual(202, code)
        self.assertEqual("calibrating", body["state"])
        thread.return_value.start.assert_called_once()
        _, models = self.ctrl.handle_get("/v1/strata/models")
        self.assertEqual("calibrating", next(c for c in models["data"] if c["name"] == "alpha")["state"])
        code, _ = self.ctrl.handle_post("/v1/strata/models/calibrate", {"name": "alpha"})
        self.assertEqual(409, code)

    def test_unsupported_benchmark_does_not_mutate_config(self):
        original = self.cfg_a_path.read_text()
        code, _ = self.ctrl.handle_post("/v1/strata/models/calibrate", {"name": "alpha", "benchmark": {"resume": True}, "options": {"temperature": 1.7}})
        self.assertEqual(400, code)
        self.assertEqual(original, self.cfg_a_path.read_text())
        self.assertIsNone(self.ctrl._cal_running)

    def test_failure_retains_config_and_exposes_error(self):
        original = self.cfg_a_path.read_text()
        self.ctrl._cal_running = "alpha"
        self.ctrl._cal_states["alpha"] = {}
        with patch.object(self.ctrl, "_post_models_start", return_value=(503, {"error": {"message": "failed load"}})):
            self.ctrl._run_calibration("alpha", self.cfg_a_path, {}, C.validate_benchmark({}), threading.Event())
        self.assertEqual(original, self.cfg_a_path.read_text())
        self.assertIsNone(self.ctrl._cal_running)
        self.assertIn("failed load", self.ctrl._cal_states["alpha"]["error"])

    def test_cancel_reports_active_and_rejects_mutations(self):
        self.ctrl._cal_running = "alpha"
        code, _ = self.ctrl.handle_post("/v1/strata/models/start", {"name": "beta"})
        self.assertEqual(409, code)
        code, body = self.ctrl.handle_post("/v1/strata/models/calibrate/cancel", {})
        self.assertEqual(200, code)
        self.assertTrue(body["cancelled"])
        self.assertTrue(self.ctrl._cal_cancel.is_set())


class DraftEngine:
    """An Inkling engine as calibration sees it: its drafter settings were read at its start."""
    batch = 0
    max_context = 4096
    SPEED_MS = {3: 2000, 5: 1000, 8: 1600}

    def __init__(self, width, adaptive, diverge_at=None):
        self.width, self.adaptive, self.diverge_at = width, adaptive, diverge_at
        self.last = {}

    def generate(self, ids, n, sampling, cancel):
        assert sampling["temperature"] == 0 and "strata_tune" not in sampling
        self.last = {"decode_ms": self.SPEED_MS[self.width] * (1 if self.adaptive else 0.9),
                     "drafts_offered": 100, "drafts_accepted": 60 + self.width}
        for i in range(128):
            if cancel.is_set():
                break
            yield i + (1 if self.diverge_at is not None and i >= self.diverge_at else 0)


class RestartService:
    def __init__(self):
        self.fifo = threading.Lock()
        self.engine = None
        self.loads = []

    def encode_prompt(self, messages, tools, kw):
        assert self.fifo.locked()
        return [1, 2, 3]


def apply_env(cfg, values):
    env = dict(cfg["env"])
    if "draft_width" in values:
        env["IK2_DRAFT_WIDTH"] = str(values["draft_width"])
    if "draft_adaptive" in values:
        env["IK2_DRAFT_ADAPT"] = "1" if values["draft_adaptive"] else "0"
    return {**cfg, "env": env}


class RestartCalibrationTests(unittest.TestCase):
    AXES = [("draft_width", (3, 5, 8)), ("draft_adaptive", (True, False))]
    BASE = {"draft_width": 8, "draft_adaptive": True}

    def run_it(self, diverge=None, cancel=None):
        svc = RestartService()
        cfg = {"env": {"IK2_DRAFT_WIDTH": "8"}}

        def load(c):
            svc.loads.append(c)
            env = c["env"]
            width, adaptive = int(env["IK2_DRAFT_WIDTH"]), env.get("IK2_DRAFT_ADAPT", "1") == "1"
            svc.engine = DraftEngine(width, adaptive, (diverge or {}).get((width, adaptive)))
        result = C.run_restarts(svc, cfg, dict(self.BASE), self.AXES, {}, cancel or threading.Event(),
                                lambda *a: None, load=load, apply=apply_env)
        return svc, cfg, result

    def test_restarts_per_setting_and_keeps_a_confirmed_winner(self):
        svc, cfg, result = self.run_it()
        self.assertTrue(result["applied"])
        self.assertEqual({"draft_width": 5, "draft_adaptive": False}, result["settings"])
        self.assertEqual({"IK2_DRAFT_WIDTH": "5", "IK2_DRAFT_ADAPT": "0"}, result["config"]["env"])
        self.assertEqual({"IK2_DRAFT_WIDTH": "8"}, cfg["env"])                 # the original is not modified
        self.assertIs(cfg, svc.loads[0])                                        # the baseline runs the card as it is
        self.assertEqual(1 + 2 + 1 + 4, result["restarts"])                    # baseline, widths 3/5, adaptive, 2 pairs
        self.assertEqual(len(svc.loads), result["restarts"])
        self.assertAlmostEqual(128 * 1000 / 1600, result["before"])
        self.assertAlmostEqual(128 * 1000 / 900, result["after"])
        self.assertEqual({63, 65, 68}, {t["drafts_accepted"] for t in result["trials"]})   # the drafter counters per start

    def test_long_context_fills_card_without_tuning(self):
        from types import SimpleNamespace
        from serve.telemetry import Telemetry
        svc = RestartService()
        svc.encode_prompt = lambda msg, *args: [1, 4 if msg[0]['content'].startswith('Notes:') else 2, 3]
        svc.tok = SimpleNamespace(encode=lambda text: [7, 8])
        memory = {}
        Telemetry._observe_memory(memory, {'gpu_mem_used': 95, 'gpus': [{'index': 0, 'mem_total': 100, 'mem_used': 80}, {'index': 1, 'mem_total': 50, 'mem_used': 15}]}, gpu=0)
        Telemetry._observe_memory(memory, {'gpu_mem_total': 100, 'gpu_mem_used': 60})
        svc.telemetry = SimpleNamespace(memory_window=lambda gpu: contextlib.nullcontext(memory))
        class Probe(DraftEngine):
            def generate(engine, ids, n, sampling, cancel):
                self.assertEqual(len(ids) + n, engine.max_context)
                self.assertEqual((ids[:2], ids[-2:]), ([1, 7], [2, 3]))
                yield from super().generate(ids, n, sampling, cancel)
                engine.last.update(prompt_ms=500, reused=8)
        res = C.run_restarts(svc, {'runtime': 'qwen4-poly'}, {'embedded_mtp': True}, [('embedded_mtp', [False])],
                             {'workload': 'long_context'}, threading.Event(), lambda *a: None,
                             load=lambda cfg: setattr(svc, 'engine', Probe(5, True)), apply=lambda *a: self.fail())
        self.assertEqual(res['outcome'], 'benchmark_complete')
        self.assertEqual(res['restarts'], 1)
        s = res['summary']
        self.assertEqual(s['prompt_tok_s'], (4096-256-8)*2)
        self.assertEqual(s['memory']['vram_peak_bytes'], 80)
        self.assertEqual(s['memory']['vram_free_bytes'], 20)
        self.assertGreaterEqual(s['cold_ttft_ms'], 0)
        self.assertTrue(s['prefix_pass'])
        self.assertRaises(ValueError, C.validate_benchmark, {'workload': 'long_context'})

    def test_long_context_reports_a_differing_repeat_instead_of_failing(self):
        from types import SimpleNamespace
        svc = RestartService()
        svc.encode_prompt = lambda msg, *args: [1, 4 if msg[0]['content'].startswith('Notes:') else 2, 3]
        svc.tok = SimpleNamespace(encode=lambda text: [7, 8])
        runs = []

        class Drift(DraftEngine):
            def generate(engine, ids, n, sampling, cancel):
                runs.append(1)
                engine.diverge_at = 3 if len(runs) == 3 else None     # the second timed answer differs early
                yield from super().generate(ids, n, sampling, cancel)
        res = C.run_restarts(svc, {'runtime': 'qwen4-poly'}, {'embedded_mtp': True}, [], {'workload': 'long_context'},
                             threading.Event(), lambda *a: None,
                             load=lambda cfg: setattr(svc, 'engine', Drift(5, True)), apply=lambda *a: self.fail())
        self.assertEqual(res['outcome'], 'benchmark_complete')
        self.assertFalse(res['summary']['prefix_pass'])
        self.assertEqual(2, len(res['trials']))

    def test_late_divergence_counts_early_divergence_rejects(self):
        _, _, late = self.run_it(diverge={(5, True): 100, (5, False): 100})
        self.assertEqual({"draft_width": 5, "draft_adaptive": False}, late["settings"])
        self.assertIn("from token 100", next(t["reason"] for t in late["trials"] if t["settings"]["draft_width"] == 5))
        _, cfg, early = self.run_it(diverge={(5, True): 10, (3, True): 10})
        self.assertNotEqual(5, early["settings"]["draft_width"])
        self.assertTrue(any(t["status"] == "rejected" and "before token 64" in t["reason"] for t in early["trials"]))

    def test_no_gain_keeps_the_card(self):
        DraftEngine.SPEED_MS, saved = {3: 1600, 5: 1600, 8: 1600}, DraftEngine.SPEED_MS
        try:
            with patch.object(DraftEngine, "generate", DraftEngine.generate):
                svc = RestartService()
                cfg = {"env": {"IK2_DRAFT_WIDTH": "8", "IK2_DRAFT_ADAPT": "1"}}
                calls = []

                def load(c):
                    calls.append(c)
                    svc.engine = DraftEngine(int(c["env"]["IK2_DRAFT_WIDTH"]), True)
                result = C.run_restarts(svc, cfg, dict(self.BASE), [("draft_width", (3, 5, 8))], {},
                                        threading.Event(), lambda *a: None, load=load, apply=apply_env)
        finally:
            DraftEngine.SPEED_MS = saved
        self.assertFalse(result["applied"])
        self.assertIs(cfg, result["config"])
        self.assertEqual(3, len(calls))                                       # no confirmation without a candidate

    def test_cancel_stops(self):
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(C.CalibrationStopped):
            self.run_it(cancel=cancel)


class InklingCalibrationRouteTests(unittest.TestCase):
    setUp = fixtures.ControllerTests.setUp
    _pin = staticmethod(fixtures.ControllerTests._pin)
    _inkling_row = fixtures.ControllerTests._inkling_row
    _maya_runtime_file = fixtures.ControllerTests._maya_runtime_file

    def maya_card(self):
        self.ctrl._catalog = [self._inkling_row()]
        self._maya_runtime_file()
        dest = self.models_dir / "ink-maya"
        self.ctrl._install_inkling_card(self.ctrl._catalog[0]["variants"][0], dest / "Inkling-2-Mini-UD-Q4_K_XL.gguf",
                                        projector=None, drafter=dest / "mtp.safetensors")
        card = self.ctrl.configs_dir / "keefer-ink-maya.json"
        self.loaded = []

        def switch(target):
            cfg = json.loads(Path(target["config"]).read_text())
            env = cfg.get("env") or {}
            self.svc.engine = DraftEngine(int(env.get("IK2_DRAFT_WIDTH", 5)), env.get("IK2_DRAFT_ADAPT", "1") != "0")
            self.loaded.append(Path(target["config"]).name)
            self.svc.model = target["id"]
            self.svc.hybrid.current_config = str(target["config"])
            self.svc.hybrid.refresh()
        self.svc._switch_to = switch
        self.svc.hybrid.switcher = switch
        self.svc.fifo = threading.Lock()
        self.svc.encode_prompt = lambda *a: [1, 2, 3]
        return card

    def test_maya_calibration_restarts_saves_the_winner_and_reports(self):
        card = self.maya_card()
        _, models = self.ctrl.handle_get("/v1/strata/models")
        cal = next(c for c in models["data"] if c["name"] == "ink-maya")["calibration"]
        self.assertTrue(cal["supported"] and cal["restarts"])
        self.assertIn("Maximum draft window: 3, 5, 8; Adaptive drafting: on, off", cal["about"])
        self.ctrl._cal_running = "ink-maya"
        self.ctrl._cal_states["ink-maya"] = {}
        self.ctrl._run_inkling_calibration("ink-maya", card, {}, C.validate_benchmark({"workload": "coding"}),
                                           threading.Event())
        self.assertIsNone(self.ctrl._cal_running)
        self.assertNotIn("ink-maya", self.ctrl._cal_states, self.ctrl._cal_states.get("ink-maya"))
        env = json.loads(card.read_text())["env"]
        self.assertEqual("0", env["IK2_DRAFT_ADAPT"])
        self.assertNotIn("IK2_DRAFT_WIDTH", env)                              # 5 is the engine's default
        self.assertIn(".calibrating-keefer-ink-maya.json", self.loaded)
        self.assertEqual("keefer-ink-maya.json", self.loaded[-1])             # the card as saved runs at the end
        self.assertFalse((card.parent / ".calibrating-keefer-ink-maya.json").exists())
        _, models = self.ctrl.handle_get("/v1/strata/models")
        view = next(c for c in models["data"] if c["name"] == "ink-maya")
        self.assertEqual("fresh", view["calibration"]["state"])
        self.assertIn("draft_width=5", view["calibration"]["args"])
        code, report = self.ctrl.handle_post("/v1/strata/models/calibrate/report", {"name": "ink-maya"})
        self.assertEqual(200, code)
        self.assertIn("restarted for every tried setting", report["report"])

    def test_route_refuses_without_drafter_and_failure_leaves_the_card(self):
        card = self.maya_card()
        cfg = self.ctrl._apply_native_inkling_options(json.loads(card.read_text()), {"mtp": False})
        card.write_text(json.dumps(cfg))
        _, models = self.ctrl.handle_get("/v1/strata/models")
        self.assertFalse(next(c for c in models["data"] if c["name"] == "ink-maya")["calibration"]["supported"])
        code, body = self.ctrl.handle_post("/v1/strata/models/calibrate", {"name": "ink-maya"})
        self.assertEqual(400, code)
        self.assertIn("DSpark", body["error"]["message"])
        cfg = self.ctrl._apply_native_inkling_options(cfg, {"mtp": True})
        card.write_text(json.dumps(cfg))
        original = card.read_text()

        def broken(*_a, **_k):
            raise RuntimeError("engine died")
        self.ctrl._cal_running = "ink-maya"
        self.ctrl._cal_states["ink-maya"] = {}
        with patch.object(DraftEngine, "generate", broken):
            self.ctrl._run_inkling_calibration("ink-maya", card, {}, C.validate_benchmark({}), threading.Event())
        self.assertIn("engine died", self.ctrl._cal_states["ink-maya"]["error"])
        self.assertEqual(original, card.read_text())
        self.assertEqual("keefer-ink-maya.json", self.loaded[-1])
