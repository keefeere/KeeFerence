import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1] / "engine" / "xolotl"
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from serve import frontend, qwen4
from serve.strata_ui import StrataUIController
import strata_tokenizer


class Qwen4PolyTest(unittest.TestCase):
    def test_calibration_compares_mtp_without_changing_context(self):
        ui = StrataUIController.__new__(StrataUIController)
        cfg = {"runtime": qwen4.RUNTIME, "args": qwen4.arguments("m.gguf", context=1048576, basinkv=True)}
        self.assertTrue(ui._calibration_capability(cfg)["restarts"])
        for enabled in (False, True):
            trial = ui._restart_calibration_options(cfg, {"embedded_mtp": enabled})
            baseline, axes = ui._inkling_calibration_plan(trial)
            self.assertEqual(baseline, {"embedded_mtp": enabled})
            self.assertEqual(axes, [("embedded_mtp", (True, False))])
            self.assertEqual(qwen4.settings(trial['args'])['max_context'], 1048576)
            self.assertIn('--basinkv', trial['args'])
        self.assertNotIn('--no-draft', cfg['args'])

    def test_developer_prompt_keeps_declared_tools(self):
        # vLLM #75205 analogue: a developer prompt (Pi, OpenAI clients) must not drop the request's tools.
        tools = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]
        msgs, tl, _ = frontend.openai_to_messages({"tools": tools, "messages": [
            {"role": "developer", "content": "DEV"}, {"role": "user", "content": "hi"}]})
        self.assertEqual([m["role"] for m in msgs], ["system", "user"])
        self.assertEqual([t["function"]["name"] if "function" in t else t["name"] for t in tl], ["bash"])

    def test_parallel_and_parking_slots_are_card_options(self):
        ui = StrataUIController.__new__(StrataUIController)
        cfg = {"runtime": qwen4.RUNTIME, "args": qwen4.arguments("m.gguf")}
        up = ui._apply_qwen4_options(cfg, {"parallel": 4, "conversation_cache_slots": 8})
        self.assertEqual(up["parallel"], 4)
        self.assertEqual(up["args"][up["args"].index("--conversation-cache-slots") + 1], "8")
        opts = {o["name"]: o["value"] for o in ui._build_card_options(up, {})}
        self.assertEqual((opts["parallel"], opts["conversation_cache_slots"]), (4, 8))
        self.assertNotIn("parallel", ui._apply_qwen4_options(up, {"parallel": 1}))
        with self.assertRaisesRegex(ValueError, "parallel"):
            ui._apply_qwen4_options(cfg, {"parallel": 9})

    def test_start_reloads_a_running_card_saved_after_its_engine_started(self):
        from types import SimpleNamespace
        ui = StrataUIController.__new__(StrataUIController)
        cfg = {"runtime": qwen4.RUNTIME, "exe": "/poly10", "args": qwen4.arguments("m.gguf"), "parallel": 4}
        switched = []
        ui._find_entry = lambda n: {"config": "c.json", "current": True, "id": "q"}
        ui._ensure_qwen_pack = lambda u, b: u
        ui.config_path = None
        gate = SimpleNamespace(use=lambda *a, **k: __import__("contextlib").nullcontext(a[1]()))
        ui.svc = SimpleNamespace(loaded=lambda: True, loaded_cfg={**cfg, "exe": "/poly16"}, switch_wait_s=1,
                                 hybrid=SimpleNamespace(gate=gate, refresh=lambda: None),
                                 _switch_to=lambda e: switched.append(e), switch_model=lambda n: switched.append("noop"))
        with patch("serve.strata_ui._runconfig.load", return_value=cfg), patch("serve.strata_ui._runconfig.save"):
            code, _ = ui._post_models_start({"name": "q"})
            self.assertEqual((code, len(switched)), (200, 1))
            self.assertNotEqual(switched[0], "noop")
            ui.svc.loaded_cfg = dict(cfg)
            ui._post_models_start({"name": "q"})
            self.assertEqual(switched[-1], "noop")

    def test_running_card_reports_a_pending_reload(self):
        from types import SimpleNamespace
        ui = StrataUIController.__new__(StrataUIController)
        cfg = {"runtime": qwen4.RUNTIME, "exe": "/poly16", "args": qwen4.arguments("m.gguf"), "parallel": 4}
        ui.svc = SimpleNamespace(loaded_cfg={**cfg, "parallel": None})
        self.assertTrue(ui._reload_pending(cfg, {"current": True}, "running"))
        self.assertFalse(ui._reload_pending(cfg, {"current": True}, "stopped"))
        ui.svc.loaded_cfg = dict(cfg)
        self.assertFalse(ui._reload_pending(cfg, {"current": True}, "running"))

    def test_long_context_requires_basin_cache(self):
        options = {"max_context": 1048576}
        cfg = {"runtime": qwen4.RUNTIME, "args": qwen4.arguments("model.gguf") + ["--threads", "8"]}
        with self.assertRaisesRegex(ValueError, "BasinKV"):
            StrataUIController._apply_qwen4_options(cfg, options)
        opts = {**options, "basinkv": True, "embedded_mtp": False}
        updated = StrataUIController._apply_qwen4_options(cfg, opts)
        self.assertEqual(qwen4.settings(updated["args"]), opts)
        self.assertNotIn("--kv", updated["args"])
        self.assertIn("--threads", updated["args"])
        self.assertNotIn("--basinkv", cfg["args"])

    def test_qwen4_settings_apply_supported_flags_and_keep_kv_preference(self):
        ui = StrataUIController.__new__(StrataUIController)
        cfg = {"runtime": qwen4.RUNTIME, "args": qwen4.arguments("model.gguf")}
        vals = {"top_k": 0, "min_p": 0.1, "answer_minutes": 45, "kv": "fp16", "basinkv": True,
                "prompt_batch": 512, "vram_reserve": 700, "conversation_cache_mib": 1024, "prompt_cache": 0}
        updated = ui._apply_qwen4_options(cfg, vals)
        args = updated["args"]
        self.assertNotIn("--kv", args)
        for flag, value in (("--prompt-batch", "512"), ("--vram-reserve-mib", "700"),
                            ("--conversation-cache-mib", "1024"), ("--prompt-cache", "0")):
            self.assertEqual(args[args.index(flag) + 1], value)
        self.assertEqual(updated["sampling"], {"top_k": 0, "min_p": 0.1})
        self.assertEqual(updated["engine_silence_s"], 2700)
        toggled = ui._apply_qwen4_options(updated, {"basinkv": False})["args"]
        self.assertEqual(toggled[toggled.index("--kv") + 1], "fp16")
        with self.assertRaisesRegex(ValueError, "vram_reserve"):
            ui._apply_qwen4_options(cfg, {"vram_reserve": 1})
        self.assertTrue({"top_k", "min_p", "kv", "prompt_batch"} <=
                        {o["name"] for o in ui._build_card_options(updated, {})})

    def test_files_view_distinguishes_embedded_mtp_from_external_draft(self):
        ui = StrataUIController.__new__(StrataUIController)
        cfg = {"runtime": qwen4.RUNTIME, "cwd": "/models"}
        with patch("serve.strata_ui._models._gguf", return_value={"mtp": True}):
            args = qwen4.arguments("model.gguf")
            draft = ui._draft_view(cfg, args, "model.gguf")
            self.assertEqual(draft, {"kind": "inside", "path": "/models/model.gguf", "in_file": True, "enabled": True})
            off = ui._draft_view(cfg, args + ["--no-draft"], "model.gguf")
            self.assertTrue(off["in_file"])
            self.assertFalse(off["enabled"])
        with patch("serve.strata_ui._models._gguf", return_value={"mtp": False}):
            self.assertFalse(ui._draft_view(cfg, args, "model.gguf")["in_file"])

    def test_pinned_split_download(self):
        catalog = json.loads((ROOT / "serve/downloads_catalog.json").read_text())
        entry = next(m for m in catalog["models"] if m["id"] == "qwen4-35b-a3b")
        v, = entry["variants"]
        self.assertEqual(v["engine"], qwen4.RUNTIME)
        self.assertEqual(len(entry["revision"]), 40)
        for i, f in enumerate(v["files"], 1):
            self.assertTrue(f["as"].endswith(f"-{i:05d}-of-00002.gguf"))
            self.assertEqual(len(f["sha256"]), 64)
        self.assertEqual(len(v["files"]), 2)

    def test_qwen4_uses_whole_token_and_the_compact_thinking_close(self):
        tok = strata_tokenizer.Tokenizer(["a", "b", "ab"], [], [1, 1, 1], "qwen4")
        self.assertEqual(tok.encode("ab"), [2])
        parser = qwen4.Qwen4OutputParser()
        events = parser.feed('Some reasoning"</think>Answer')
        self.assertTrue(any(e.kind == "content" and "Answer" in e.text for e in events))
        with patch.dict(frontend.EFFORT, clear=True):
            frontend.use_family("qwen4")
            self.assertEqual(frontend.effort_kwargs("medium"), {"reasoning_effort": "high"})
            self.assertEqual(frontend.effort_kwargs("off"), {"enable_thinking": False})
