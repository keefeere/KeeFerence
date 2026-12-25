"""A declared tool name written in another case, with `-` for `_`, or one or two letters off.

Seen with Qwen4-35B-A3B through Pi (4 days, 2634 requests, 29 refused calls): `Bash` for `bash` (23, the Claude Code
spelling), `mcp__mv-mcp__search_notes` for `mcp__mv_mcp__search_notes`, `codememode` for `codemode`.  Such a call runs as
the declared tool, and the next request that carries its result tells the model what it wrote.  Invented names
(`ssh`, `exec`) still go back as text.

    python -m unittest serve.test_tool_name_fuzzy -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import frontend  # noqa: E402
from serve.test_tool_name_alias import call_text, plain_tool, run_parser, text_of  # noqa: E402

PI = [plain_tool(n) for n in ("read", "bash", "edit", "write", "codemode", "mcp__mv_mcp__search_notes")]


def calls(evs):
    return [e.call for e in evs if e.kind == "tool_call"]


class FuzzyToolNames(unittest.TestCase):
    def test_near_spellings_run_as_the_declared_tool(self):
        for written, declared in (("Bash", "bash"), ("BASH", "bash"), ("codememode", "codemode"),
                                  ("mcp__mv-mcp__search_notes", "mcp__mv_mcp__search_notes"), ("raed", "read"),
                                  ("Write", "write")):
            for width in (0, 1, 4):
                with self.subTest(written=written, width=width):
                    evs, parser = run_parser("Checking.\n" + call_text(written), PI, width)
                    self.assertEqual([c.name for c in calls(evs)], [declared])
                    self.assertEqual(calls(evs)[0].arguments, {"url": "https://example.com"})
                    self.assertEqual(text_of(evs).strip(), "Checking.")
                    self.assertEqual(parser.renamed, {written: declared})
                    self.assertIn("ran as the declared tool", frontend.renamed_call_note(calls(evs)[0].id))

    def test_invented_or_far_names_stay_text(self):
        for written in ("ssh", "exec", "read_e4665b", "shell", "codemod_run"):
            with self.subTest(written=written):
                raw = "Done.\n" + call_text(written)
                evs, parser = run_parser(raw, PI)
                self.assertEqual(calls(evs), [])
                self.assertEqual(text_of(evs), raw)
                self.assertEqual(parser.unread_names, [written])
                self.assertEqual(parser.renamed, {})

    def test_an_exact_name_is_not_noted(self):
        evs, parser = run_parser(call_text("bash"), PI)
        self.assertEqual([c.name for c in calls(evs)], ["bash"])
        self.assertEqual(parser.renamed, {})
        self.assertEqual(frontend.renamed_call_note(calls(evs)[0].id), "")

    def test_two_close_tools_are_not_guessed(self):
        tools = [plain_tool("reads"), plain_tool("readx")]
        evs, parser = run_parser(call_text("read"), tools)
        self.assertEqual(calls(evs), [])
        tools = [plain_tool("Bash"), plain_tool("bash")]
        evs, _ = run_parser(call_text("BASH"), tools)
        self.assertEqual(calls(evs), [])

    def test_the_result_tells_the_model(self):
        evs, _ = run_parser(call_text("Bash"), PI)
        cid = calls(evs)[0].id
        req = {"messages": [
            {"role": "user", "content": "list files"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": cid, "type": "function", "function": {"name": "bash", "arguments": "{\"url\": \"x\"}"}}]},
            {"role": "tool", "tool_call_id": cid, "content": "a.txt"},
            {"role": "tool", "tool_call_id": "call_other", "content": "b.txt"},
        ]}
        msgs, _tools, _kw = frontend.openai_to_messages(req)
        tool_msgs = [m for m in msgs if m["role"] == "tool"]
        self.assertTrue(tool_msgs[0]["content"].startswith("a.txt\n\n[KeeFerence: you called the tool \"Bash\""))
        self.assertEqual(tool_msgs[1]["content"], "b.txt")
        self.assertTrue(all("_call_id" not in m for m in msgs))
        again, _t, _k = frontend.openai_to_messages(req)          # the same note every time: the prompt start is stable
        self.assertEqual(again, msgs)

    def test_the_registry_is_bounded(self):
        for i in range(frontend.RENAMED_CALLS_MAX + 10):
            frontend.note_renamed_call(f"call_b{i}", "Bash", "bash")
        self.assertEqual(frontend.renamed_call_note("call_b0"), "")
        self.assertNotEqual(frontend.renamed_call_note(f"call_b{frontend.RENAMED_CALLS_MAX + 9}"), "")


if __name__ == "__main__":
    unittest.main()
