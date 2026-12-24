import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine" / "xolotl"))
from serve import frontend, inkling, server


class InklingEffortTopKTests(unittest.TestCase):
    def tearDown(self):
        frontend.use_family(None)

    def test_inkling_levels_pass_through(self):
        frontend.use_family("inkling2")
        got = {k: inkling.effort_value(inkling.effort_from_kwargs(frontend.effort_kwargs(k)))
               for k in ("none", "minimal", "low", "medium", "high", "xhigh", "max")}
        self.assertEqual({"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99,
                          "max": 0.99}, got)
        frontend.use_family("qwen4exp")
        self.assertEqual({"enable_thinking": False}, frontend.effort_kwargs("minimal"))   # Qwen keeps its table

    def test_top_k_zero(self):
        keys = server.StrataEngine.sampling_keys
        self.assertIn(" top_k=0", keys({"top_k": 0, "temperature": 1.0}, top_k_cap=1000))
        self.assertIn(" top_k=64", keys({"top_k": 0, "temperature": 1.0}))
        self.assertIn(" top_k=0", keys({"top_k": 5000}, top_k_cap=1000))
        self.assertEqual(0, server.model_card_sampling("inkling2_loop", True)["top_k"])
        self.assertEqual(0, server.sampling_defaults_from_config({"sampling": {"top_k": 0}})["top_k"])
        self.assertEqual("minimal", server.clean_shared_defaults({"reasoning_effort": "minimal"})["reasoning_effort"])


    def _svc(self, family="inkling2", effort=None):
        svc = object.__new__(server.Service)
        svc.shared, svc.config_effort, svc.family = {}, effort, family
        svc.reasoning_budget_configured, svc.budget_by_effort = False, None
        return svc

    def test_budget_follows_effort(self):
        svc = self._svc(effort="minimal")
        self.assertEqual(2048, svc.with_shared({}, "openai")["reasoning_budget_tokens"])          # card default
        self.assertEqual(8192, svc.with_shared({"reasoning_effort": "medium"}, "openai")["reasoning_budget_tokens"])
        self.assertNotIn("reasoning_budget_tokens", svc.with_shared({"reasoning_effort": "high"}, "openai"))
        self.assertEqual(500, svc.with_shared({"reasoning_budget_tokens": 500}, "openai")["reasoning_budget_tokens"])
        self.assertEqual(8192, svc.with_shared({"output_config": {"effort": "medium"}}, "anthropic")
                         ["reasoning_budget_tokens"])
        svc.budget_by_effort = {"minimal": 0}
        self.assertNotIn("reasoning_budget_tokens", svc.with_shared({}, "openai"))
        svc = self._svc(family=None, effort="minimal")
        self.assertNotIn("reasoning_budget_tokens", svc.with_shared({}, "openai"))             # Qwen: unchanged
        svc = self._svc(effort="minimal")
        svc.reasoning_budget_configured = True
        self.assertNotIn("reasoning_budget_tokens", svc.with_shared({}, "openai"))             # config's budget wins

    def test_wrapped_reasoning_is_not_replayed(self):
        svc = self._svc()
        svc.reasoning_wrap_up_text = inkling.REASONING_WRAP_UP
        msgs = [{"role": "user", "content": "q"},
                {"role": "assistant", "reasoning_content": "fine thought", "content": "a1"},
                {"role": "user", "content": "q2"},
                {"role": "assistant", "content": "a2", "reasoning_content":
                    "Wait - but. Wait - but.\n\nI have thought about this long enough; time to give my answer."},
                {"role": "user", "content": "q3"}]
        got = svc.render_prompt(msgs, None, {"reasoning_effort": "minimal"})
        self.assertIn("fine thought", got)
        self.assertNotIn("Wait - but", got)
        self.assertIn("a2", got)
        self.assertIn("reasoning_content", msgs[3])          # the caller's messages are not changed

    def test_copied_reasoning_is_not_replayed(self):
        svc = self._svc()
        svc.reasoning_wrap_up_text = inkling.REASONING_WRAP_UP
        loop = "COPIED " + "let me check how the registry is built once more. " * 12
        turn = {"role": "assistant", "content": "", "reasoning_content": loop,
                "tool_calls": [{"id": "c", "type": "function", "function": {"name": "bash", "arguments": {}}}]}
        msgs = [{"role": "user", "content": "q"},
                {"role": "assistant", "reasoning_content": "UNIQUE " + "a different thought entirely. " * 20, "content": "a"},
                {"role": "user", "content": "q2"}, dict(turn), {"role": "tool", "tool_call_id": "c", "content": "r"},
                dict(turn, reasoning_content=loop + " x"), {"role": "tool", "tool_call_id": "c", "content": "r"}]
        got = svc.render_prompt(msgs, None, {"reasoning_effort": "minimal"})
        self.assertEqual(1, got.count("COPIED"))             # the first stays (the prompt before it is unchanged)
        self.assertIn("UNIQUE", got)
        before = svc.render_prompt(msgs[:5], None, {"reasoning_effort": "minimal"})   # ... as it was before the copy
        self.assertTrue(got.startswith(before[:before.index("COPIED") + 200]))
        self.assertGreaterEqual(got.count("bash"), 2)               # the calls themselves stay

    def test_snap_points(self):
        svc = self._svc()
        class Tok:
            def encode(self, text, parse_special=False):
                return [{"<|message_user|>": 1, "<|message_model|>": 2, "<|message_system|>": 3,
                         "<|message_tool|>": 4}[text]]
        class Eng:
            top_k_cap = 1000
        svc.tok, svc.engine = Tok(), Eng()
        ids = [3] + [9] * 300 + [1] + [9] * 50 + [2] + [9] * 50 + [1] + [9] * 20 + [4] + [9] * 5
        self.assertEqual([301, 403, 424], svc._inkling_snap_points(ids))
        Eng.top_k_cap = 64
        self.assertIsNone(svc._inkling_snap_points(ids))

    def test_lenient_tool_calls(self):
        def call(raw, name="bash"):
            t = inkling.InklingTranslator(thinking=False)
            t.tool_json, t.tool_name = [raw], name
            return t._emit_call()
        ok = call('{"args": {"command": "ls"}}')
        self.assertIn("command", ok)
        for raw in ('```json\n{"args": {"command": "ls"}}\n```', "{'args': {'command': 'ls',},}",
                    '{"arguments": {"command": "ls"}}', '{"args": "{\\"command\\": \\"ls\\"}"}', '{"command": "ls"}'):
            self.assertEqual(ok, call(raw), raw)
        self.assertEqual("", call('{"command": "ls"', "bash"))
        self.assertEqual("", call('{"command": "ls"}', None))          # no header and no name: not a call

    def test_prompt_divergence_note(self):
        import contextlib, io
        svc = self._svc()
        class Tok:
            def decode(self, ids):
                return " ".join(map(str, ids))
        svc.tok = Tok()
        a = list(range(20000))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            svc._note_prompt_divergence(a)
            svc._note_prompt_divergence(a + [1, 2, 3])                    # a continuation: silent
            svc._note_prompt_divergence(a[:9000] + [7] + a[9000:] + [5])  # changed in the middle
        self.assertEqual(1, out.getvalue().count("prompt history changed"))
        self.assertIn("at token 9000", out.getvalue())

    def test_restore_keeps_order_with_empty_thinking(self):
        import collections, threading
        svc = self._svc()
        class Tok:
            def decode(self, ids):
                return "".join(ids)
        svc.tok, svc.reasoning_mu, svc.recent_reasoning = Tok(), threading.Lock(), collections.OrderedDict()
        call = [{"id": "c", "type": "function", "function": {"name": "bash", "arguments": {"command": "ls"}}}]
        res = "the same tool output, long enough to be a tail of forty-eight characters"
        prompt = [res, "<|end_message|><|message_model|>"]
        svc._remember_reasoning(prompt, True, "", call, "")                      # the first repeat thought nothing
        svc._remember_reasoning(prompt + ["[Note from the server, not the user: x]"], True, "", call, "SECOND")
        turn = lambda: {"role": "assistant", "content": "", "tool_calls": call}
        msgs = [{"role": "user", "content": "q"}, {"role": "tool", "content": res}, turn(),
                {"role": "tool", "content": res}, turn(), {"role": "tool", "content": res}]
        svc._restore_reasoning(msgs, log=False)
        self.assertNotIn("reasoning_content", msgs[2])
        self.assertEqual("SECOND", msgs[4].get("reasoning_content"))
        msgs = [{"role": "user", "content": "q"}, {"role": "tool", "content": res}, turn(),          # the client sent
                {"role": "tool", "content": res}, dict(turn(), reasoning_content="SECOND"),          # the thinking back
                {"role": "tool", "content": res}]
        svc.recent_reasoning.clear()
        svc._remember_reasoning(prompt, True, "", call, "SECOND")
        svc._restore_reasoning(msgs, log=False)
        self.assertNotIn("reasoning_content", msgs[2])
        svc.recent_reasoning.clear()                                             # after a restart: only the newest
        svc._remember_reasoning(prompt, True, "", call, "NEWEST")
        msgs = [{"role": "user", "content": "q"}, {"role": "tool", "content": res}, turn(),
                {"role": "tool", "content": res}, turn(), {"role": "tool", "content": res}]
        svc._restore_reasoning(msgs, log=False)
        self.assertNotIn("reasoning_content", msgs[2])
        self.assertEqual("NEWEST", msgs[4].get("reasoning_content"))

    def test_conversation_label(self):
        sys_ = {"role": "system", "content": "x\n<project_instructions path=\"/home/u/src/demo-app/AGENTS.md\">\n..."}
        self.assertEqual("demo-app \u00b7 fix the import job", server.conversation_label(
            [sys_, {"role": "user", "content": "fix the\nimport job"}, {"role": "user", "content": "later"}]))
        got = server.conversation_label([sys_, {"role": "user", "content": server._CONV_COMPACTED +
                                         " into the following summary:\n\n<summary>\n## Goal\nShip OCR capture\n"}])
        self.assertEqual("demo-app \u00b7 \u21bb Ship OCR capture", got)
        self.assertIsNone(server.conversation_label([]))

    def test_answer_loop_coverage(self):
        loop = ("Wait - but the extension writes the envelope before calling openURL. And the app receives the URL "
                "after the extension calls openURL. So the app should read the envelope after the extension writes "
                "it. Unless - the handler fires before the extension writes the envelope. ") * 60
        self.assertGreaterEqual(server.reasoning_repeat_coverage(loop), server.LOOP_ANSWER_COVERAGE)
        prose = " ".join(f"step {i} changes field_{i} to value {i * 7} because the caller {i % 13} needs it"
                         for i in range(300))
        self.assertLess(server.reasoning_repeat_coverage(prose), server.LOOP_ANSWER_COVERAGE)




class FairLockTest(unittest.TestCase):
    def test_the_longest_waiter_goes_next(self):
        import threading, time
        from serve.server import FairLock
        lock, order, stop = FairLock(), [], time.monotonic() + 3.0
        lock.acquire()

        def third():                                    # arrives once and waits in short pieces, as a queued request does
            while not lock.acquire(timeout=0.05):
                pass
            order.append("C"); time.sleep(0.01); lock.release()

        def pair(name):                                 # the two that alternate: back in line as soon as they are done
            while time.monotonic() < stop and "C" not in order:
                with lock:
                    order.append(name); time.sleep(0.01)

        ts = [threading.Thread(target=pair, args=("A",)), threading.Thread(target=pair, args=("B",))]
        for t in ts: t.start()
        time.sleep(0.05)
        c = threading.Thread(target=third); c.start(); time.sleep(0.05)
        lock.release()
        for t in ts + [c]: t.join(5)
        self.assertIn("C", order)
        self.assertLessEqual(order.index("C"), 2, order)   # after the two already waiting, not after minutes
        self.assertFalse(lock.locked())

    def test_it_is_a_lock(self):
        from serve.server import FairLock
        lock = FairLock()
        self.assertTrue(lock.acquire(blocking=False)); self.assertTrue(lock.locked())
        self.assertFalse(lock.acquire(blocking=False)); self.assertFalse(lock.acquire(timeout=0.02))
        lock.release()
        with lock:
            self.assertTrue(lock.locked())
        self.assertFalse(lock.locked())
        self.assertRaises(RuntimeError, lock.release)


if __name__ == "__main__":
    unittest.main()
