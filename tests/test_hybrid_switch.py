"""#38, step 2b: the real switch `Service._switch_to` and request-driven `switch_on_request` (vendored Xolotl).

The server side needs `serve.server`, which needs `jinja2` and `regex`, hence the `skipUnless`:
without them this file is simply skipped.
The fake `start_model` stands in for the whole engine launch: checked is not "did strata start" but whether the
service belongs to the new model after a switch, whether the old one was really released, and how HTTP reacts.
"""
from __future__ import annotations

import _thread
import contextlib
import io
import json
import os
import signal
import struct
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
_engine = ROOT / "engine" / "xolotl"
if _engine.is_dir() and str(_engine) not in sys.path:
    sys.path.insert(0, str(_engine))

try:
    from serve import dsml               # noqa: E402
    from serve import hybrid as H          # noqa: E402
    from serve import server as S          # noqa: E402
    HAVE_SERVER = True
except Exception:                          # jinja2 / regex: only in the venv
    HAVE_SERVER = False


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    bs = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


_B2U = _gpt2_bytes_to_unicode()
TOK_THINK_OPEN = 257
TOK_THINK_CLOSE = 258
TOK_IM_START = 259
TOK_IM_END = 260
TOK_ENDOFTEXT = 261


def write_tok(folder: Path, *, deepseek: bool = False, extra_template_prefix: str = "") -> Path:
    """A complete byte-level BPE tokenizer for `ST.Tokenizer` + `end_token_ids` different from `ByteTokenizer`."""
    folder.mkdir(parents=True, exist_ok=True)
    vocab = {_B2U[b]: b for b in range(256)}
    types = [1] * 256
    # the merged token "ab" (id 256) for merges.txt, plus service/control tokens from 257 on
    vocab["ab"] = 256
    types.append(1)
    specials = [
        ("<think>", 4),            # 257
        ("</think>", 4),           # 258
        ("<|im_start|>", 3),       # 259
        ("<|im_end|>", 3),         # 260
        ("<|endoftext|>", 3),      # 261
    ]
    for tok, kind in specials:
        vocab[tok] = len(types)
        types.append(kind)
    (folder / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (folder / "merges.txt").write_text("a b", encoding="utf-8")
    (folder / "token_type.json").write_text(json.dumps(types), encoding="utf-8")
    (folder / "tokenizer.json").write_text(
        json.dumps({"pre": "qwen35", "special_ids": {"eos": TOK_IM_END}}), encoding="utf-8")
    if deepseek:
        (folder / "chat_template.jinja").write_text(
            "{# calls> #}{% for m in messages %}{{ m.content }}{% endfor %}", encoding="utf-8")
    elif extra_template_prefix and HAVE_SERVER:
        base = (Path(S.__file__).resolve().parent / "chat_template.jinja").read_text(encoding="utf-8")
        (folder / "chat_template.jinja").write_text(extra_template_prefix + base, encoding="utf-8")
    return folder


def write_gguf(path: Path, *, arch: str = "qwen4exp", name: str = "Model") -> Path:
    """A minimal GGUF v3 (zero tensors): the registry must see the file and say \"available\"."""
    def s(v: str) -> bytes:
        raw = v.encode("utf-8")
        return struct.pack("<Q", len(raw)) + raw

    def meta(k: str, kind: int, v) -> bytes:
        return s(k) + struct.pack("<I", kind) + (s(v) if kind == 8 else struct.pack("<I", v))

    entries = [meta("general.architecture", 8, arch), meta("general.name", 8, name),
               meta("general.size_label", 8, "9B-A1B"), meta(f"{arch}.context_length", 4, 4096)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<I", 0x46554747) + struct.pack("<IQQ", 3, 0, len(entries)) + b"".join(entries))
    return path


class Engine:
    """A fake engine: holds what `_switch_to` / `unload` / `_run` ask of it."""

    def __init__(self, name: str, max_context: int = 8192, reply_char: str = "A", on_generate=None):
        self.name = name
        self.max_context = max_context
        self.reply_char = reply_char
        self.on_generate = on_generate
        self._alive = True
        self.unloaded = 0
        self.closed = 0
        self.restarted = 0
        self.batch = 0
        self.info: dict = {}
        self.last = None

    def alive(self) -> bool:
        return self._alive

    def unload(self):
        self.unloaded += 1
        self._alive = False

    def close(self):
        self.closed += 1

    def restart(self):
        self.restarted += 1
        self._alive = True

    def generate(self, prompt, max_new, sampling, cancel, embeddings=None):
        if self.on_generate is not None:
            self.on_generate(self, prompt, sampling, cancel)
        # If the template opened <think>, close the reasoning first so the parser emits content
        if TOK_THINK_OPEN in prompt[-6:]:
            yield TOK_THINK_CLOSE
        yield ord(self.reply_char)
        yield TOK_IM_END


class FakeVoice:
    def __init__(self):
        self.stopped = 0

    def stop(self):
        self.stopped += 1


@unittest.skipUnless(HAVE_SERVER, "serve.server needs jinja2 and regex")
class SwitchTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)
        self.addCleanup(self.dir.cleanup)
        self.tokenizer = write_tok(self.root / "tok")
        self.cfg = {"exe": str(self.root / "engine"), "cwd": str(self.root),
                    "args": ["--native", str(self.root / "m.gguf"), "--max-context", "4096"],
                    "model_name": "other-model", "tokenizer": str(self.tokenizer), "aliases": "om, o-model",
                    "arch": "qwen4exp", "sampling": {"temperature": 0.3}}
        (self.root / "engine").write_text("#!/bin/sh\n", encoding="utf-8")
        write_gguf(self.root / "m.gguf", arch="qwen4exp", name="Other Model")
        self.cfg_path = self.root / "strata-other-model.json"
        self.cfg_path.write_text(json.dumps(self.cfg), encoding="utf-8")

        self.old = Engine("loaded-one")
        template = S.ChatTemplate(Path(S.__file__).parent / "chat_template.jinja")
        self.svc = S.Service(self.old, S.ByteTokenizer(), template, model_name="loaded-one")
        self.svc.switch_on_request = True
        self.svc.aliases = ["lo"]
        self.svc.config_path = str(self.root / "strata-loaded-one.json")
        self.svc.hybrid = H.Hybrid(self.svc.config_path, root=self.root)
        self.target = {"id": "other-model", "config": str(self.cfg_path), "status": "available",
                       "problem": None, "current": False, "aliases": ["om", "o-model"]}
        self._start = S.start_model
        S.start_model = lambda cfg, tok, **kw: self.start(cfg, tok, **kw)
        self.addCleanup(setattr, S, "start_model", self._start)
        self.started_with = []

    def start(self, cfg, tok, **kw):
        self.started_with.append((cfg.get("model_name"), kw.get("lazy"), kw.get("offline")))
        return {"cfg": cfg, "engine": Engine(cfg.get("model_name") or "other-model", max_context=4096),
                "vision": None, "sampling_defaults": {"temperature": 0.3}, "effort_end": [],
                "groups": None, "split": None, "env": {}, "lazy": False, "exe": cfg["exe"]}

    def test_first_model_switches_from_empty_placeholder(self):
        self.old._alive = False
        self.svc._switch_to(self.target)
        self.assertTrue(self.svc.loaded())
        self.assertEqual('other-model', self.svc.model)
        self.assertEqual(str(self.cfg_path), self.svc.hybrid.current_config)
        self.assertEqual(0, self.old.restarted)

    def test_failed_first_model_does_not_restart_empty_placeholder(self):
        self.old._alive = False
        def fail(*args, **kwargs):
            raise RuntimeError('bad model')
        S.start_model = fail
        with self.assertRaisesRegex(S.SwitchFailed, 'no model is loaded'):
            self.svc._switch_to(self.target)
        self.assertEqual(0, self.old.restarted)
        self.assertFalse(self.svc.loaded())

    # ------------------------------------------------------------------ the happy path
    def test_after_the_switch_the_service_is_the_other_model(self):
        self.svc._switch_to(self.target)
        self.assertEqual("other-model", self.svc.model)
        self.assertEqual(4096, self.svc.engine.max_context)
        self.assertEqual("other-model", self.svc.engine.name)
        self.assertNotEqual(self.old, self.svc.engine)
        self.assertEqual(1, self.old.unloaded)                             # VRAM and file mappings went back
        self.assertEqual(1, self.old.closed)
        self.assertEqual(["om", "o-model"], self.svc.aliases)              # the previous model's aliases are gone
        self.assertEqual(0.3, self.svc.sampling_defaults["temperature"])
        self.assertEqual(str(self.cfg_path), self.svc.config_path)
        self.assertEqual(str(self.cfg_path), self.svc.hybrid.current_config)
        self.assertTrue(next(e for e in self.svc.hybrid.models() if e["id"] == "other-model")["current"])

    def test_the_new_tokenizer_owns_the_reader_after_the_switch(self):
        """The old PromptEncoder belonged to the previous model: after a switch the reader is new, not inherited."""
        prompts_before, stop_before = self.svc.prompts, self.svc.stop_ids
        self.svc._switch_to(self.target)
        self.assertIsNotNone(self.svc.prompts)
        self.assertIsNot(prompts_before, self.svc.prompts)
        self.assertNotEqual(stop_before, self.svc.stop_ids)
        self.assertEqual({TOK_IM_END, TOK_ENDOFTEXT}, self.svc.stop_ids)
        self.assertEqual(S.OutputParser, self.svc.parser_cls)

    def test_the_model_starts_as_the_service_is_told(self):
        self.svc.offline = True
        self.svc._switch_to(self.target)
        self.assertEqual([("other-model", False, True)], self.started_with)

    def test_family_and_reader_reset_across_architectures(self):
        """`set_model_reader` must precede `set_family`, and an architecture change clears/sets the family parser."""
        self.svc.set_family("deepseek41")
        self.assertIs(dsml.DsmlOutputParser, self.svc.parser_cls)

        self.svc._switch_to(self.target)
        self.assertIsNone(self.svc.family)
        self.assertIs(S.OutputParser, self.svc.parser_cls)
        self.assertTrue(self.svc.thinking_model)
        self.assertFalse(self.svc.structured_compact)

        ds_tok = write_tok(self.root / "tok-ds", deepseek=True)
        write_gguf(self.root / "ds.gguf", arch="deepseek41", name="DeepSeek")
        ds_cfg_path = self.root / "strata-ds.json"
        ds_cfg_path.write_text(json.dumps({
            "exe": str(self.root / "engine"), "cwd": str(self.root),
            "args": ["--native", str(self.root / "ds.gguf"), "--max-context", "4096"],
            "model_name": "ds-model", "tokenizer": str(ds_tok), "arch": "deepseek41",
        }), encoding="utf-8")
        ds_target = {"id": "ds-model", "config": str(ds_cfg_path), "status": "available",
                     "problem": None, "current": False, "aliases": []}
        self.svc._switch_to(ds_target)
        self.assertEqual("deepseek41", self.svc.family)
        self.assertIs(dsml.DsmlOutputParser, self.svc.parser_cls)
        self.assertEqual({TOK_IM_END}, self.svc.stop_ids)

    def test_old_model_artifacts_and_voice_sidecars_are_cleaned_up(self):
        """A switch stops voice_servers and clears the old model's speech/asr/gpu/vision/counter/restore state."""
        voice = FakeVoice()
        restore_file = self.root / "restore.slot"
        restore_file.write_text("slot", encoding="utf-8")
        self.svc.voice_servers = {"asr": voice}
        self.svc.speech_cfg = {"exe": "x"}
        self.svc.asr_native = {"exe": "y"}
        self.svc.gpu_indices = [1, 2]
        self.svc.gpu_index = 2
        self.svc.counter = ("k", object())
        self.svc.vision_held = True
        self.svc.restore_after_load = str(restore_file)

        self.svc._switch_to(self.target)
        self.assertEqual(1, voice.stopped)
        self.assertEqual({}, self.svc.voice_servers)
        self.assertIsNone(self.svc.speech_cfg)
        self.assertIsNone(self.svc.asr_native)
        self.assertEqual([], self.svc.gpu_indices)
        self.assertEqual(0, self.svc.gpu_index)
        self.assertIsNone(self.svc.counter)
        self.assertFalse(self.svc.vision_held)
        self.assertIsNone(self.svc.restore_after_load)
        self.assertFalse(restore_file.exists())

    # ------------------------------------------------------------------ the ways it can go wrong
    def test_a_config_that_cannot_be_read_stops_nothing(self):
        bad = {"id": "ghost", "config": str(self.root / "strata-ghost.json"), "status": "available",
               "problem": None, "current": False, "aliases": []}
        with self.assertRaises(ValueError):
            self.svc._switch_to(bad)
        self.assertEqual(0, self.old.unloaded)
        self.assertEqual("loaded-one", self.svc.model)

    def test_a_model_that_does_not_start_leaves_the_earlier_one_loaded(self):
        def boom(cfg, tok, **kw):
            raise RuntimeError("engine exited before READY")
        S.start_model = boom
        with self.assertRaises(S.SwitchFailed) as e:
            self.svc._switch_to(self.target)
        self.assertIn("is loaded again", str(e.exception))
        self.assertEqual(1, self.old.unloaded)
        self.assertEqual(1, self.old.restarted)                            # the previous one was brought back
        self.assertIs(self.old, self.svc.engine)
        self.assertEqual("loaded-one", self.svc.model)

    def test_a_running_request_wins_and_nothing_is_stopped(self):
        self.assertTrue(self.svc.fifo.acquire(blocking=False))             # someone holds the queue
        self.addCleanup(self.svc.fifo.release)
        self.svc.switch_wait_s = 0.1
        with self.assertRaises(S.ModelBusy):
            self.svc._switch_to(self.target)
        self.assertEqual(0, self.old.unloaded)

    def test_a_busy_service_refuses_even_with_a_free_fifo(self):
        with self.svc.status_lock:
            self.svc.status["busy"] = True
        self.svc.switch_wait_s = 0.1
        with self.assertRaises(S.ModelBusy):
            self.svc._switch_to(self.target)
        self.assertEqual(0, self.old.unloaded)

    # ------------------------------------------------------------------ through the gate, as a request does
    def test_use_model_switches_once_and_holds_the_new_model(self):
        self.svc.hybrid.switcher = self.svc._switch_to
        with self.svc.use_model("other-model"):
            self.assertEqual("other-model", self.svc.model)
            self.assertEqual([("other-model", False, False)], self.started_with)
        self.assertEqual("other-model", self.svc.model)

    def test_a_request_naming_the_loaded_model_never_switches(self):
        self.svc.hybrid.switcher = self.svc._switch_to
        with self.svc.use_model("loaded-one"):
            self.assertEqual([], self.started_with)
        self.assertEqual("loaded-one", self.svc.model)

    def test_main_with_strata_engine_starts_and_stops_cleanly(self):
        cfg_path = self.root / "strata-main-strata.json"
        cfg_path.write_text(json.dumps({**self.cfg, "switch_on_request": True}), encoding="utf-8")
        started_engines = []
        orig_start = S.start_model

        def capture_start(cfg, tok, **kw):
            out = orig_start(cfg, tok, **kw)
            started_engines.append(out["engine"])
            return out

        S.start_model = capture_start
        for sig_name in ("SIGTERM", "SIGHUP"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:
                prev = signal.getsignal(sig)
                self.addCleanup(signal.signal, sig, prev)

        events = []

        def on_event(kind, payload):
            events.append((kind, payload))
            if kind == "ready":
                threading.Timer(0.05, _thread.interrupt_main).start()

        with mock.patch.dict(os.environ, {"STRATA_NO_PRESET": "1"}), \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            os.environ.pop("STRATA_API_KEY", None)
            rc = S.main(
                ["--engine", "strata", "--config", str(cfg_path), "--host", "127.0.0.1", "--port", "0", "--no-api-key"],
                lifecycle_event=on_event,
            )

        self.assertEqual(0, rc)
        self.assertEqual(["ready", "stopping", "stopped"], [k for k, _ in events])
        self.assertEqual(1, len(started_engines))
        self.assertEqual(1, started_engines[0].closed)


@unittest.skipUnless(HAVE_SERVER, "serve.server needs jinja2 and regex")
class OnRequestTests(unittest.TestCase):
    """HTTP routes /v1/models, /v1/chat/completions, /v1/messages, /v1/responses, /v1/messages/count_tokens,
    /v1/load and /v1/unload on top of the real Handler and fake engines."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)
        self.addCleanup(self.dir.cleanup)

        (self.root / "engine").write_text("#!/bin/sh\n", encoding="utf-8")
        self.tok_a = write_tok(self.root / "tok-a")
        self.tok_b = write_tok(self.root / "tok-b", extra_template_prefix="beta model\n")

        write_gguf(self.root / "a.gguf", arch="qwen4exp", name="Alpha")
        write_gguf(self.root / "b.gguf", arch="qwen35moe", name="Beta")

        self.cfg_a_path = self.root / "strata-alpha.json"
        self.cfg_b_path = self.root / "strata-beta.json"
        self.cfg_gone_path = self.root / "strata-gone.json"

        self.cfg_a = {"exe": str(self.root / "engine"), "cwd": str(self.root),
                      "args": ["--native", str(self.root / "a.gguf"), "--max-context", "4096"],
                      "model_name": "alpha", "tokenizer": str(self.tok_a), "arch": "qwen4exp"}
        self.cfg_b = {"exe": str(self.root / "engine"), "cwd": str(self.root),
                      "args": ["--native", str(self.root / "b.gguf"), "--max-context", "4096"],
                      "model_name": "beta", "tokenizer": str(self.tok_b), "aliases": "b, beta-alias",
                      "arch": "qwen35moe"}
        self.cfg_gone = {"exe": str(self.root / "engine"), "cwd": str(self.root),
                         "args": ["--native", str(self.root / "missing.gguf"), "--max-context", "4096"],
                         "model_name": "gone", "tokenizer": str(self.tok_b), "arch": "qwen35moe"}

        self.cfg_a_path.write_text(json.dumps(self.cfg_a), encoding="utf-8")
        self.cfg_b_path.write_text(json.dumps(self.cfg_b), encoding="utf-8")
        self.cfg_gone_path.write_text(json.dumps(self.cfg_gone), encoding="utf-8")

        self.on_generate = None
        self.on_start = None
        self.starts: list[str] = []
        self.beta_starts = 0

        tpl_a = S.ChatTemplate(Path(S.__file__).parent / "chat_template.jinja")
        tok_a, _, _ = S.model_tokenizer(self.cfg_a, strict=True)
        self.engine_a = Engine("alpha", max_context=4096, reply_char="A",
                               on_generate=lambda *args: self.on_generate(*args) if self.on_generate else None)
        self.svc = S.Service(self.engine_a, tok_a, tpl_a, model_name="alpha")
        self.svc.model_arch = "qwen4exp"
        self.svc.config_path = str(self.cfg_a_path)
        self.svc.switch_on_request = True
        self.svc.hybrid = H.Hybrid(self.svc.config_path, root=self.root, switcher=self.svc._switch_to)

        self._orig_start = S.start_model
        S.start_model = lambda cfg, tok, **kw: self._fake_start(cfg, tok, **kw)
        self.addCleanup(setattr, S, "start_model", self._orig_start)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), S.make_handler(self.svc))
        self.port = self.httpd.server_port
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self._stop_server)

    def _stop_server(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def _fake_start(self, cfg, tok, **kw):
        name = cfg.get("model_name")
        self.starts.append(name)
        if name == "beta":
            self.beta_starts += 1
        if self.on_start is not None:
            self.on_start(name, cfg)
        reply = "B" if name == "beta" else "A"
        eng = Engine(name, max_context=4096, reply_char=reply,
                     on_generate=lambda *args: self.on_generate(*args) if self.on_generate else None)
        return {"cfg": cfg, "engine": eng, "vision": None, "sampling_defaults": {}, "effort_end": [],
                "groups": None, "split": None, "env": {}, "lazy": False, "exe": cfg["exe"]}

    def _req(self, path: str, body: dict | None = None, headers: dict | None = None) -> tuple[int, dict]:
        url = f"http://127.0.0.1:{self.port}{path}"
        data = None if body is None else json.dumps(body).encode("utf-8")
        hdrs = dict(headers or {})
        if body is not None:
            hdrs.setdefault("Content-Type", "application/json")
        req = urllib.request.Request(url, data=data, headers=hdrs, method="GET" if body is None else "POST")
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8"))

    # ------------------------------------------------------------------ /v1/models
    def test_models_lists_every_installed_model_when_on_request(self):
        code, body = self._req("/v1/models")
        self.assertEqual(200, code)
        by_id = {m["id"]: m for m in body["data"]}
        self.assertIn("alpha", by_id)
        self.assertEqual("loaded", by_id["alpha"]["status"]["value"])
        self.assertIn("beta", by_id)
        self.assertEqual("unloaded", by_id["beta"]["status"]["value"])
        self.assertIn("b", by_id)
        self.assertNotIn("gone", by_id)                                     # unavailable ones go to /hybrid problems, not to /v1/models

        code_h, h = self._req("/hybrid")
        self.assertEqual(200, code_h)
        self.assertIn("gone", [p["id"] for p in h["problems"]])

        self.svc.switch_on_request = False
        code2, body2 = self._req("/v1/models")
        self.assertEqual(200, code2)
        self.assertEqual(["alpha"], [m["id"] for m in body2["data"]])

    # ------------------------------------------------------------------ switching across dialects
    def test_chat_completions_switches_to_the_named_model_and_answers_as_it(self):
        code, r = self._req("/v1/chat/completions", {
            "model": "beta", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(200, code)
        self.assertEqual("beta", r["model"])
        self.assertEqual("B", r["choices"][0]["message"]["content"])

        code2, r2 = self._req("/v1/chat/completions", {
            "model": "b", "messages": [{"role": "user", "content": "again"}]})
        self.assertEqual(200, code2)
        self.assertEqual("b", r2["model"])
        self.assertEqual("B", r2["choices"][0]["message"]["content"])
        self.assertEqual(["beta"], self.starts)                              # alias b does not restart beta

        code3, r3 = self._req("/v1/chat/completions", {
            "model": "alpha", "messages": [{"role": "user", "content": "back"}]})
        self.assertEqual(200, code3)
        self.assertEqual("alpha", r3["model"])
        self.assertEqual("A", r3["choices"][0]["message"]["content"])
        self.assertEqual(["beta", "alpha"], self.starts)

    def test_messages_and_responses_switch_too(self):
        code, r = self._req("/v1/messages", {
            "model": "beta", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(200, code)
        self.assertEqual("beta", r["model"])
        text_blocks = [b["text"] for b in r["content"] if b.get("type") == "text"]
        self.assertEqual(["B"], text_blocks)

        code2, r2 = self._req("/v1/responses", {
            "model": "alpha", "input": "hi"})
        self.assertEqual(200, code2)
        self.assertEqual("alpha", r2["model"])
        msgs = [item for item in r2["output"] if item.get("type") == "message"]
        self.assertEqual("A", msgs[0]["content"][0]["text"])

    def test_count_tokens_uses_the_named_model_without_switching(self):
        code_a, r_a = self._req("/v1/messages/count_tokens", {
            "model": "alpha", "messages": [{"role": "user", "content": "hello"}]})
        code_b, r_b = self._req("/v1/messages/count_tokens", {
            "model": "beta", "messages": [{"role": "user", "content": "hello"}]})
        self.assertEqual(200, code_a)
        self.assertEqual(200, code_b)
        self.assertGreater(r_b["input_tokens"], r_a["input_tokens"])
        self.assertEqual("alpha", self.svc.model)
        self.assertEqual(0, self.beta_starts)

    # ------------------------------------------------------------------ /v1/load & /v1/unload
    def test_load_and_unload_accept_another_installed_model(self):
        code1, r1 = self._req("/v1/unload", {"model": "beta"})
        self.assertEqual(200, code1)
        self.assertEqual("not loaded", r1["status"])
        self.assertEqual("alpha", self.svc.model)

        code2, r2 = self._req("/v1/load", {"model": "beta"})
        self.assertEqual(200, code2)
        self.assertEqual("loaded", r2["status"])
        self.assertEqual("beta", self.svc.model)
        self.assertEqual(1, self.beta_starts)

        code3, r3 = self._req("/v1/unload", {"model": "beta"})
        self.assertEqual(200, code3)
        self.assertEqual("unloaded", r3["status"])
        self.assertFalse(self.svc.loaded())

        code4, r4 = self._req("/v1/load", {"model": "no-such"})
        self.assertEqual(404, code4)
        self.assertIn("not found", r4["error"]["message"])

    # ------------------------------------------------------------------ error paths
    def test_unlisted_model_uses_loaded_one_while_unavailable_is_a_400(self):
        code1, r1 = self._req("/v1/chat/completions", {
            "model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(200, code1)
        self.assertEqual("alpha", r1["model"])
        self.assertEqual("A", r1["choices"][0]["message"]["content"])

        code2, r2 = self._req("/v1/chat/completions", {
            "model": "gone", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(400, code2)
        self.assertIn("cannot be loaded", r2["error"]["message"])
        self.assertIn("missing", r2["error"]["message"])
        self.assertEqual("alpha", self.svc.model)
        self.assertEqual(0, self.engine_a.unloaded)

    def test_a_failed_switch_is_a_503_and_leaves_the_earlier_model(self):
        S.start_model = lambda cfg, tok, **kw: (_ for _ in ()).throw(RuntimeError("CUDA out of memory"))
        code, r = self._req("/v1/chat/completions", {
            "model": "beta", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(503, code)
        self.assertIn("is loaded again", r["error"]["message"])
        self.assertEqual("alpha", self.svc.model)
        self.assertTrue(self.svc.loaded())

    # ------------------------------------------------------------------ concurrency & loading state
    def test_a_switch_waits_for_a_running_request_and_runs_requests_for_the_new_model_after(self):
        in_alpha = threading.Event()
        release_alpha = threading.Event()
        switching_beta = threading.Event()
        release_switch = threading.Event()

        def on_gen(eng, prompt, sampling, cancel):
            if eng.name == "alpha":
                in_alpha.set()
                release_alpha.wait(timeout=10)

        def on_start(name, cfg):
            if name == "beta":
                switching_beta.set()
                release_switch.wait(timeout=10)

        self.on_generate = on_gen
        self.on_start = on_start

        res = {}

        def call(key: str, model: str):
            res[key] = self._req("/v1/chat/completions", {
                "model": model, "messages": [{"role": "user", "content": key}]})

        t_a = threading.Thread(target=call, args=("a", "alpha"))
        t_a.start()
        self.assertTrue(in_alpha.wait(timeout=5))

        t_b1 = threading.Thread(target=call, args=("b1", "beta"))
        t_b2 = threading.Thread(target=call, args=("b2", "beta"))
        t_b1.start()
        t_b2.start()

        # While alpha is working, beta does not switch yet (users == 1)
        time.sleep(0.05)
        self.assertFalse(switching_beta.is_set())

        release_alpha.set()
        self.assertTrue(switching_beta.wait(timeout=5))

        # While the switch to beta is in progress, /v1/models shows beta as "loading"
        code_m, body_m = self._req("/v1/models")
        self.assertEqual(200, code_m)
        beta_entry = next(m for m in body_m["data"] if m["id"] == "beta")
        self.assertEqual("loading", beta_entry["status"]["value"])

        release_switch.set()
        t_a.join(timeout=10)
        t_b1.join(timeout=10)
        t_b2.join(timeout=10)

        self.assertEqual((200, "A"), (res["a"][0], res["a"][1]["choices"][0]["message"]["content"]))
        self.assertEqual((200, "B"), (res["b1"][0], res["b1"][1]["choices"][0]["message"]["content"]))
        self.assertEqual((200, "B"), (res["b2"][0], res["b2"][1]["choices"][0]["message"]["content"]))
        self.assertEqual(1, self.beta_starts)

    def test_api_models_routes_switch_and_unload(self):
        code, listing = self._req("/api/models")
        self.assertEqual(200, code)
        self.assertEqual("alpha", listing["current"])
        self.assertEqual({"alpha", "beta", "gone"}, {m["id"] for m in listing["models"]})

        code_c, cur = self._req("/api/models/current")
        self.assertEqual(200, code_c)
        self.assertEqual("alpha", cur["name"])
        self.assertTrue(cur["loaded"])
        self.assertTrue(cur["model"]["current"])

        code_bad, _ = self._req("/api/models/load", {})
        self.assertEqual(400, code_bad)

        code_404, _ = self._req("/api/models/load", {"model": "no-such"})
        self.assertEqual(404, code_404)

        code_l, loaded = self._req("/api/models/load", {"model": "beta"})
        self.assertEqual(200, code_l)
        self.assertEqual("loaded", loaded["status"])
        self.assertEqual("beta", self.svc.model)

        _, listing2 = self._req("/api/models")
        self.assertEqual("beta", listing2["current"])

        code_u, unl = self._req("/api/models/unload", {})
        self.assertEqual(200, code_u)
        self.assertEqual("unloaded", unl["status"])
        self.assertFalse(self.svc.loaded())

        _, cur2 = self._req("/api/models/current")
        self.assertFalse(cur2["loaded"])

        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
        self.assertIn('id="model-select"', html)


if __name__ == "__main__":
    unittest.main()
