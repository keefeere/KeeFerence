"""#38, phase A step 1: `serve.model_gate.py` - the model lease and switching when nothing is running.

The fake "engine" here is just a counter and an event list: Gate deliberately starts and stops nothing,
it only decides who goes and in what order. So these tests run without a GPU and without jinja2.
"""
from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine" / "xolotl"))

from serve.model_gate import Cancelled, ModelGate  # noqa: E402


class FakeEngine:
    """A model in VRAM: `load()` of successful attempts and `boom` for the one that does not start."""

    def __init__(self, current="a", *, boom=()):
        self.current_model = current
        self.boom = set(boom)
        self.events: list[str] = []
        self.load_delay = 0.0
        self.loads = 0
        self.lock = threading.Lock()

    def switch(self, target):
        def do():
            if self.load_delay:
                time.sleep(self.load_delay)
            with self.lock:
                if target in self.boom:
                    self.events.append(f"fail:{target}")
                    raise RuntimeError(f"{target} does not start")
                self.current_model = target
                self.loads += 1
                self.events.append(f"load:{target}")
        return do


def run(gate, engine, target, log, name, *, cancel=None, timeout=None):
    def body():
        try:
            with gate.use(target, engine.switch(target), cancel=cancel, timeout=timeout):
                log.append(f"run:{name}:{engine.current_model}")
                time.sleep(0.05)
                log.append(f"end:{name}")
        except BaseException as e:                                # recorded so the test can see it
            log.append(f"{name}:{type(e).__name__}")
    t = threading.Thread(target=body)
    t.start()
    return t


class GateTests(unittest.TestCase):
    def setUp(self):
        self.log: list[str] = []

    def wait(self, *threads):
        for t in threads:
            t.join(5)
            self.assertFalse(t.is_alive(), "blocked forever")

    def test_the_loaded_model_needs_no_switch_and_runs_concurrently(self):
        engine = FakeEngine(current="a")
        gate = ModelGate(lambda: engine.current_model)
        self.wait(run(gate, engine, "a", self.log, "r1"), run(gate, engine, "a", self.log, "r2"))
        self.assertEqual([], engine.events)                                   # no switch at all
        self.assertIn("run:r1:a", self.log)
        self.assertIn("run:r2:a", self.log)
        self.assertLess(self.log.index("run:r1:a"), self.log.index("end:r1"))

    def test_another_model_waits_until_nothing_holds_the_lease(self):
        engine = FakeEngine(current="a")
        gate = ModelGate(lambda: engine.current_model)
        first = run(gate, engine, "a", self.log, "r1")
        time.sleep(0.01)                                                        # r1 already holds the lease
        second = run(gate, engine, "b", self.log, "r2")
        self.wait(first, second)
        self.assertEqual(["load:b"], engine.events)
        self.assertLess(self.log.index("end:r1"), self.log.index("run:r2:b"))   # nothing ran during the switch

    def test_a_request_for_the_loaded_model_waits_behind_a_pending_switch(self):
        """r3 came later and wants the loaded model, but a switch is ahead of it: it waits instead of overtaking."""
        engine = FakeEngine(current="a")
        engine.load_delay = 0.15
        gate = ModelGate(lambda: engine.current_model)
        first = run(gate, engine, "a", self.log, "r1")
        time.sleep(0.01)
        switcher = run(gate, engine, "b", self.log, "r2")
        time.sleep(0.02)
        later = run(gate, engine, "a", self.log, "r3")
        self.wait(first, switcher, later)
        self.assertEqual(["load:b", "load:a"], engine.events)
        self.assertLess(self.log.index("end:r1"), self.log.index("run:r2:b"))
        self.assertLess(self.log.index("end:r2"), self.log.index("run:r3:a"))

    def test_every_request_waiting_for_a_model_fails_with_its_failed_switch(self):
        engine = FakeEngine(current="a", boom={"b"})
        gate = ModelGate(lambda: engine.current_model)
        first = run(gate, engine, "a", self.log, "r1")
        time.sleep(0.01)
        waiters = [run(gate, engine, "b", self.log, f"w{i}") for i in range(3)]
        self.wait(first, *waiters)
        for i in range(3):
            self.assertIn(f"w{i}:RuntimeError", self.log)
        self.assertEqual(["fail:b"], engine.events)                             # and it was not tried again
        self.assertEqual("a", engine.current_model)

    def test_any_never_switches(self):
        engine = FakeEngine(current="a")
        gate = ModelGate(lambda: engine.current_model)
        with gate.use(gate.ANY, engine.switch("z")):
            self.assertEqual("a", engine.current_model)
        self.assertEqual([], engine.events)

    def test_a_waiting_client_that_leaves_gives_its_place_back(self):
        engine = FakeEngine(current="a")
        gate = ModelGate(lambda: engine.current_model)
        first = run(gate, engine, "a", self.log, "r1")
        time.sleep(0.01)
        cancel = threading.Event()
        waiting = run(gate, engine, "b", self.log, "r2", cancel=cancel)
        time.sleep(0.02)
        cancel.set()
        self.wait(waiting)
        self.assertIn("r2:Cancelled", self.log)
        self.wait(first)
        self.assertEqual([], engine.events)                                      # no switch happened

    def test_a_waiting_client_can_give_up_on_a_timeout(self):
        engine = FakeEngine(current="a")
        engine.load_delay = 0.2
        gate = ModelGate(lambda: engine.current_model)
        first = run(gate, engine, "a", self.log, "r1")
        time.sleep(0.01)
        slow = run(gate, engine, "b", self.log, "r2", timeout=0.01)             # will not get the lease in time
        self.wait(first, slow)
        self.assertIn("r2:TimeoutError", self.log)

    def test_the_current_name_is_asked_every_time_not_remembered(self):
        engine = FakeEngine(current="a")
        seen = []
        gate = ModelGate(lambda: seen.append(engine.current_model) or engine.current_model)
        with gate.use("a", engine.switch("a")):
            pass
        self.assertTrue(seen)


if __name__ == "__main__":
    unittest.main()
