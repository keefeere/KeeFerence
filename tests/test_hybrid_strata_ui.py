"""Tests for M-Strata Models / Downloads / Settings backend & web UI in KeeFerence."""
from __future__ import annotations

import json
import os
import stat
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

ROOT = Path(__file__).resolve().parents[1]
_engine = ROOT / "engine" / "xolotl"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if _engine.is_dir() and str(_engine) not in sys.path:
    sys.path.insert(0, str(_engine))

from serve import hybrid as H        # noqa: E402
from serve import strata_ui as UI    # noqa: E402
from tests.test_hybrid_switch import Engine, write_tok  # noqa: E402

try:
    from serve import server as S    # noqa: E402
    HAVE_SERVER = True
except Exception:
    HAVE_SERVER = False


def write_gguf_with_template(
    path: Path,
    *,
    arch: str = "qwen4exp",
    name: str = "Test Model",
    chat_template: str | None = "{% for m in messages %}{{ m.content }}{% endfor %}",
) -> Path:
    def s(v: str) -> bytes:
        raw = v.encode("utf-8")
        return struct.pack("<Q", len(raw)) + raw

    def meta(k: str, kind: int, v) -> bytes:
        return s(k) + struct.pack("<I", kind) + (s(v) if kind == 8 else struct.pack("<I", v))

    entries = [
        meta("general.architecture", 8, arch),
        meta("general.name", 8, name),
        meta("general.size_label", 8, "9B-A1B"),
        meta(f"{arch}.context_length", 4, 32768),
    ]
    if chat_template is not None:
        entries.append(meta("tokenizer.chat_template", 8, chat_template))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        struct.pack("<I", 0x46554747) + struct.pack("<IQQ", 3, 0, len(entries)) + b"".join(entries)
    )
    return path


def write_fake_hfdownloader(path: Path) -> Path:
    script = """#!/usr/bin/env python3
import json
import pathlib
import sys
import time

args = sys.argv[1:]
if "--dry-run" in args:
    repo = args[args.index("download") + 1] if "download" in args else "owner/repo"
    filt = args[args.index("-F") + 1] if "-F" in args else "Model-Q4_K_M.gguf"
    items = [{"path": name, "size": 4096} for name in filt.split(",") if name]
    print(json.dumps({"repo": repo, "commit": "abc1234deadbeef", "items": items}))
    sys.exit(0)

if "--sleep" in args:
    print(json.dumps({"downloaded": 100, "totalBytes": 4096, "path": "slow.gguf"}), flush=True)
    time.sleep(10)
    sys.exit(0)

if "--local-dir" in args:
    dest = pathlib.Path(args[args.index("--local-dir") + 1])
    dest.mkdir(parents=True, exist_ok=True)
    filt = args[args.index("-F") + 1] if "-F" in args else "Downloaded-Q4_K_M.gguf"
    fname = filt.split(",")[0]
    if not fname.lower().endswith(".gguf"):
        fname += ".gguf"
    print(json.dumps({"downloaded": 2048, "totalBytes": 4096, "path": fname}), flush=True)
    # Write a minimal valid GGUF header (v3, 0 tensors, 1 metadata key)
    import struct
    def s(v):
        b = v.encode("utf-8")
        return struct.pack("<Q", len(b)) + b
    entry = s("general.architecture") + struct.pack("<I", 8) + s("qwen4exp")
    (dest / fname).write_bytes(struct.pack("<I", 0x46554747) + struct.pack("<IQQ", 3, 0, 1) + entry)
    print(json.dumps({"downloaded": 4096, "totalBytes": 4096, "path": fname}), flush=True)
    sys.exit(0)

sys.exit(1)
"""
    path.write_text(script, encoding="utf-8")
    os.chmod(path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
    return path


class _DuckService:
    """CPU-only minimal service stand-in for controller unit tests without serve.server."""

    def __init__(self, cfg_path: Path, model_name: str = "alpha"):
        self.config_path = str(cfg_path)
        self.model = model_name
        self.host = "127.0.0.1"
        self.port = 9945
        self.hybrid: H.Hybrid | None = H.Hybrid(cfg_path, root=cfg_path.parent)
        self._loaded = True
        self.unload_calls = 0
        self.switched: list[str] = []

        def _fake_switcher(target: dict):
            self.model = target["id"]
            self.config_path = str(target["config"])
            self.switched.append(target["id"])
            if self.hybrid is not None:
                self.hybrid.current_config = str(target["config"])
                self.hybrid.models(force=True)
            self._loaded = True

        self.hybrid.switcher = _fake_switcher
        self._switch_to = _fake_switcher

    def loaded(self) -> bool:
        return self._loaded

    def unload(self) -> str:
        self.unload_calls += 1
        was = self._loaded
        self._loaded = False
        return "unloaded" if was else "not loaded"

    def switch_model(self, name: str) -> dict:
        assert self.hybrid is not None
        entries = self.hybrid.models(force=True)
        hit = next((e for e in entries if e["id"] == name), None)
        if hit is None:
            raise KeyError(name)
        self._switch_to(hit)
        return hit


class StaticWebAssetsTests(unittest.TestCase):
    def test_web_assets_and_catalog_exist(self):
        web = _engine / "serve" / "web"
        html = (web / "index.html").read_text(encoding="utf-8")
        app_js = (web / "app.js").read_text(encoding="utf-8")
        models_js = (web / "models-ui.js").read_text(encoding="utf-8")
        css = (web / "app.css").read_text(encoding="utf-8")

        for token in (
            'id="tab-btn-models"',
            'id="tab-btn-settings"',
            'id="view-models"',
            'id="view-settings"',
            'id="folder-picker"',
            'id="models-subtab-compat"',
            'id="models-pane-compat"',
            'id="model-card-tab-calibration"',
            'id="model-card-panel-calibration"',
            'id="calibration-report"',
            'web/models-ui.js',
        ):
            self.assertIn(token, html)

        self.assertIn("KeeFerenceApp", app_js)
        self.assertIn("KeeFerenceModelsUI", app_js)
        self.assertIn("KeeFerenceModelsUI", models_js)
        self.assertIn("/v1/strata/models/stop", models_js)
        self.assertIn("/v1/strata/about", models_js)
        self.assertIn(".view--models", css)
        self.assertIn(".view--settings", css)
        self.assertIn(".compat-table", css)
        self.assertIn(".model-calibration", css)

        cat = json.loads((_engine / "serve" / "downloads_catalog.json").read_text(encoding="utf-8"))
        self.assertIn("models", cat)
        self.assertGreaterEqual(len(cat["models"]), 30)


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)
        self.addCleanup(self.dir.cleanup)

        self.configs = self.root / "configs"
        self.configs.mkdir()
        self.models_dir = self.root / "dl-models"
        self.models_dir.mkdir()
        self.tok = write_tok(self.root / "tok")
        self.engine_bin = self.root / "fake-engine"
        self.engine_bin.write_text("#!/bin/sh\n", encoding="utf-8")

        self.gguf_a = write_gguf_with_template(
            self.root / "local-a" / "alpha-iq3.gguf",
            arch="qwen4exp",
            name="Alpha Model",
            chat_template="{% set x = ''.__class__ %}{{ messages[0].content }}",
        )
        self.cfg_a_path = self.configs / "strata-alpha.json"
        self.cfg_a_path.write_text(json.dumps({
            "exe": str(self.engine_bin),
            "cwd": str(self.root),
            "args": ["--native", str(self.gguf_a), "--max-context", "32768", "--kv", "int8"],
            "model_name": "alpha",
            "display_name": "Alpha",
            "arch": "qwen4exp",
            "tokenizer": str(self.tok),
            "host": "127.0.0.1",
            "port": 9945,
        }), encoding="utf-8")

        self.gguf_b = write_gguf_with_template(
            self.models_dir / "beta-pkg" / "beta-q4.gguf",
            arch="qwen4exp",
            name="Beta Model",
        )
        self.cfg_b_path = self.configs / "strata-beta.json"
        self.cfg_b_path.write_text(json.dumps({
            "exe": str(self.engine_bin),
            "cwd": str(self.root),
            "args": ["--native", str(self.gguf_b), "--max-context", "16384", "--kv", "fp16"],
            "model_name": "beta",
            "display_name": "Beta",
            "arch": "qwen4exp",
            "tokenizer": str(self.tok),
        }), encoding="utf-8")

        self.hf_bin = write_fake_hfdownloader(self.root / "hfdownloader")
        self.svc = _DuckService(self.cfg_a_path, model_name="alpha")
        self.cal_dir = self.root / "calibration"
        self.cal_dir.mkdir()
        self.ctrl = UI.StrataUIController(
            self.svc,
            self.cfg_a_path,
            hfdownloader_bin=str(self.hf_bin),
            calibration_dir=self.cal_dir,
        )
        # Point downloads_root into tmp folder so tests never touch ~
        code, _ = self.ctrl.handle_post("/v1/strata/config/settings", {
            "values": {"models.downloads_root": str(self.models_dir), "models.default_root": str(self.models_dir)}
        })
        self.assertEqual(200, code)

    def test_models_list_start_options_pin_and_stop(self):
        code, body = self.ctrl.handle_get("/v1/strata/models")
        self.assertEqual(200, code)
        self.assertEqual("running", body["state"])
        self.assertEqual("alpha", body["running"])
        names = [c["name"] for c in body["data"]]
        self.assertEqual("alpha", names[0])  # running card sorted first
        self.assertIn("beta", names)

        alpha = body["data"][0]
        opt_names = {o["name"] for o in alpha["options"]}
        for expected in ("thinking", "temperature", "max_context", "kv", "mtp", "switch_faster_long_prompts", "speed_tail_skip"):
            self.assertIn(expected, opt_names)

        # Pin beta, then clear pin
        code, res = self.ctrl.handle_post("/v1/strata/models/pin", {"name": "beta"})
        self.assertEqual(200, code)
        self.assertEqual("beta", res["pinned"])
        _, after_pin = self.ctrl.handle_get("/v1/strata/models")
        self.assertTrue(next(c for c in after_pin["data"] if c["name"] == "beta")["pinned"])

        # Start beta with modified options (persists into strata-beta.json and switches)
        code, start_res = self.ctrl.handle_post("/v1/strata/models/start", {
            "name": "beta",
            "options": {
                "thinking": "medium",
                "temperature": 0.45,
                "max_context": 65536,
                "kv": "q4_0",
                "switch_faster_long_prompts": True,
                "speed_tail_skip": 0.15,
            },
        })
        self.assertEqual(200, code)
        self.assertEqual("beta", start_res["running"])
        saved_b = json.loads(self.cfg_b_path.read_text(encoding="utf-8"))
        self.assertEqual("medium", saved_b["reasoning_effort"])
        self.assertEqual(0.45, saved_b["sampling"]["temperature"])
        self.assertIn("--max-context", saved_b["args"])
        self.assertEqual("65536", saved_b["args"][saved_b["args"].index("--max-context") + 1])
        self.assertEqual("1", saved_b["env"]["STRATA_KVA"])
        self.assertEqual("0.15", saved_b["env"]["STRATA_TAIL_SKIP"])

        # Stop running model
        code, stop_res = self.ctrl.handle_post("/v1/strata/models/stop", {})
        self.assertEqual(200, code)
        self.assertEqual("stopped", stop_res["state"])
        self.assertFalse(self.svc.loaded())

    def test_template_inspection_risk_detection_and_ack(self):
        code, info = self.ctrl.handle_post("/v1/strata/cards/template", {"name": "alpha"})
        self.assertEqual(200, code)
        self.assertEqual("frontend", info["mode"])
        self.assertTrue(info["available"])
        self.assertEqual(64, len(info["sha256"]))
        self.assertTrue(any(r["code"] == "dunder_attr" for r in info["risks"]))

        # Refuses embedded without acknowledge
        code_bad, _ = self.ctrl.handle_post("/v1/strata/cards/template", {
            "name": "alpha", "mode": "embedded", "sha256": info["sha256"],
        })
        self.assertEqual(400, code_bad)

        # Accepts embedded with acknowledge + matching sha256
        code_ok, saved = self.ctrl.handle_post("/v1/strata/cards/template", {
            "name": "alpha", "mode": "embedded", "sha256": info["sha256"], "acknowledge": True,
        })
        self.assertEqual(200, code_ok)
        self.assertEqual("embedded", saved["mode"])
        self.assertFalse(saved["needs_review"])

        # Revert to frontend
        code_fe, saved_fe = self.ctrl.handle_post("/v1/strata/cards/template", {"name": "alpha", "mode": "frontend"})
        self.assertEqual(200, code_fe)
        self.assertEqual("frontend", saved_fe["mode"])

    def test_vision_off_does_not_store_string_or_crash(self):
        # Starting with vision='off' must not write string "off" into cfg["vision"]
        cfg_b = json.loads(self.cfg_b_path.read_text(encoding="utf-8"))
        cfg_b["vision"] = {"exe": "strata-vision", "gpu": True, "mmproj": "/tmp/mmproj.gguf"}
        self.cfg_b_path.write_text(json.dumps(cfg_b), encoding="utf-8")

        code, res = self.ctrl.handle_post("/v1/strata/models/start", {
            "name": "beta",
            "options": {"vision": "off"},
        })
        self.assertEqual(200, code)
        self.assertEqual("beta", res["running"])
        saved_b = json.loads(self.cfg_b_path.read_text(encoding="utf-8"))
        self.assertEqual("off", saved_b.get("ui_vision_device"))
        self.assertNotIsInstance(saved_b.get("vision"), str)
        self.assertNotIn("vision", saved_b)
        self.assertIsInstance(saved_b.get("vision_disabled"), dict)

        # Re-enabling vision on CPU restores the dict cleanly with gpu=False
        code_cpu, _ = self.ctrl.handle_post("/v1/strata/models/start", {
            "name": "beta",
            "options": {"vision": "cpu"},
        })
        self.assertEqual(200, code_cpu)
        saved_cpu = json.loads(self.cfg_b_path.read_text(encoding="utf-8"))
        self.assertIsInstance(saved_cpu.get("vision"), dict)
        self.assertFalse(saved_cpu["vision"]["gpu"])
        self.assertNotIn("--vision", saved_cpu["args"])
        self.assertNotIn("--vision-cpu", saved_cpu["args"])

        code_gpu, _ = self.ctrl.handle_post("/v1/strata/models/start", {
            "name": "beta",
            "options": {"vision": "gpu"},
        })
        self.assertEqual(200, code_gpu)
        saved_gpu = json.loads(self.cfg_b_path.read_text(encoding="utf-8"))
        self.assertNotIn("--vision", saved_gpu["args"])
        self.assertNotIn("--vision-cpu", saved_gpu["args"])

        if HAVE_SERVER:
            # Legacy broken config containing string "vision": "off" must not crash vision_env or clean up options
            legacy_cfg = {**cfg_b, "vision": "off"}
            self.assertEqual({}, S.vision_env(legacy_cfg, {}))

    def test_pictures_resolve_local_encoder_and_projector(self):
        from unittest.mock import patch
        root = self.cfg_b_path.parent / "vision-fixture"
        repo = root / "KeeFerence"
        encoder = root / "Xolotl" / "engine" / "strata-vision"
        encoder.parent.mkdir(parents=True)
        encoder.write_text("#!/bin/sh\nexit 0\n")
        encoder.chmod(0o755)
        model = write_gguf_with_template(root / "weights" / "model.gguf")
        projector = model.parent / "mmproj-Qwen3.8-Flash-Next-BF16.gguf"
        projector.write_bytes(b"projector fixture")
        cfg = {"arch": "qwen4exp", "args": ["--native", str(model)]}
        with patch.object(UI, "_REPO_ROOT", repo):
            enabled = self.ctrl._apply_options_to_cfg(cfg, {"vision": "cpu"})
            self.assertEqual(str(encoder), enabled["vision"]["exe"])
            self.assertEqual(str(projector), enabled["vision"]["mmproj"])
            self.assertEqual(str(model), enabled["vision"]["model"])
            self.assertFalse(enabled["vision"]["gpu"])
            self.assertEqual(300, enabled["vision"]["max_tokens"])
            disabled = self.ctrl._apply_options_to_cfg(enabled, {"vision": "off"})
            self.assertNotIn("vision", disabled)
            restored = self.ctrl._apply_options_to_cfg(disabled, {"vision": "gpu"})
            self.assertTrue(restored["vision"]["gpu"])
            self.assertNotIn("vision_disabled", restored)
            projector.unlink()
            with self.assertRaisesRegex(ValueError, "mmproj"):
                self.ctrl._apply_options_to_cfg(cfg, {"vision": "cpu"})
            with self.assertRaisesRegex(ValueError, "model family"):
                self.ctrl._apply_options_to_cfg({**cfg, "arch": "llama"}, {"vision": "gpu"})

    def test_low_ram_and_qwen_pack_migration(self):
        # low_ram maps to strata's --mmap-experts / --resident-experts flags (never --low-ram)
        c1, _ = self.ctrl.handle_post("/v1/strata/models/start", {
            "name": "beta",
            "options": {"low_ram": "mmap"},
        })
        self.assertEqual(200, c1)
        s1 = json.loads(self.cfg_b_path.read_text(encoding="utf-8"))
        self.assertIn("--mmap-experts", s1["args"])
        self.assertNotIn("--resident-experts", s1["args"])
        self.assertNotIn("--low-ram", s1["args"])

        c2, _ = self.ctrl.handle_post("/v1/strata/models/start", {
            "name": "beta",
            "options": {"low_ram": "resident"},
        })
        self.assertEqual(200, c2)
        s2 = json.loads(self.cfg_b_path.read_text(encoding="utf-8"))
        self.assertIn("--resident-experts", s2["args"])
        self.assertNotIn("--mmap-experts", s2["args"])
        self.assertNotIn("--low-ram", s2["args"])

        c3, _ = self.ctrl.handle_post("/v1/strata/models/start", {
            "name": "beta",
            "options": {"low_ram": "off"},
        })
        self.assertEqual(200, c3)
        s3 = json.loads(self.cfg_b_path.read_text(encoding="utf-8"))
        self.assertNotIn("--mmap-experts", s3["args"])
        self.assertNotIn("--resident-experts", s3["args"])
        self.assertNotIn("--low-ram", s3["args"])

        # Real (non-empty) qwen4exp GGUF with --model migrates via iq_pack.py --compat-bf16
        from types import SimpleNamespace
        from unittest import mock
        from tools import gguf_reader

        gyro_dir = self.models_dir / "gyro-s"
        gyro_dir.mkdir()
        gyro_gguf = gyro_dir / "Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf"
        gyro_gguf.write_bytes(b"GGUF-stub")
        pack_dir = gyro_dir / "pack"

        def _fake_run(cmd, **_kw):
            out_dir = Path(cmd[cmd.index("--out") + 1])
            (out_dir / "tokenizer").mkdir(parents=True, exist_ok=True)
            (out_dir / "native_experts.txt").write_text("# stub\n", encoding="utf-8")
            (out_dir / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        fake_gf = SimpleNamespace(
            metadata={"general.architecture": "qwen4exp"},
            tensors=[SimpleNamespace(name="per_layer_token_embd.weight")],
        )
        broken_cfg = {
            "exe": str(self.engine_bin),
            "args": ["--model", str(gyro_gguf), "--low-ram", "mmap", "--vision-cpu", "--max-context", "32768"],
            "model_name": "gyro-s",
            "display_name": "Gyro S",
            "arch": "qwen4exp",
            "tokenizer": str(self.tok),
        }
        with mock.patch.object(gguf_reader, "GGUFFile", return_value=fake_gf), \
             mock.patch("serve.strata_ui.subprocess.run", side_effect=_fake_run) as run_mock:
            fixed = self.ctrl._ensure_qwen_pack(broken_cfg, base_cfg={"layer_split": "auto"})

        run_mock.assert_called_once()
        cmd = run_mock.call_args.args[0]
        self.assertIn("--compat-bf16", cmd)
        args = fixed["args"]
        self.assertNotIn("--model", args)
        self.assertNotIn("--low-ram", args)
        self.assertNotIn("--vision-cpu", args)
        self.assertEqual(str(pack_dir), args[args.index("--pack") + 1])
        self.assertEqual(str(gyro_gguf), args[args.index("--native") + 1])
        self.assertEqual(str(gyro_gguf), args[args.index("--ple-gguf") + 1])
        self.assertIn("--mmap-experts", args)
        self.assertIn("--expert-cache", args)
        self.assertIn("--prefill", args)
        self.assertEqual(str(pack_dir / "tokenizer"), fixed["tokenizer"])
        self.assertEqual("auto", fixed["layer_split"])

    def test_about_and_calibration_records(self):
        build_info = {
            "built": "2026-11-12T11:32:58Z",
            "commit": "431591fc3f12",
            "ggml": "3cf03257f219",
            "cuda_arch": "86;120",
            "features": ["dual-math"],
            "engines": [],
        }
        (self.configs / "build.json").write_text(json.dumps(build_info), encoding="utf-8")
        (self.cal_dir / "alpha.json").write_text(json.dumps({
            "schema_version": 1,
            "card": "alpha",
            "args": ["--pcie-frac", "0.35"],
            "baseline_tok_s": 50.0,
            "best_tok_s": 68.5,
            "date": "2026-11-12T15:48:10Z",
            "auto_recalibrate": True,
        }), encoding="utf-8")
        (self.cal_dir / "gemma-4-unmatched.json").write_text(json.dumps({
            "schema_version": 1,
            "card": "gemma-4-26B-A4B-it-Q8_0",
            "profile": "gemma4",
            "args": [],
            "baseline_tok_s": 80.7,
            "best_tok_s": 80.7,
            "date": "2026-11-12T17:42:29Z",
        }), encoding="utf-8")
        (self.cal_dir / "benchmark-alpha.history.json").write_text(json.dumps([{
            "id": "hist-1",
            "label": "Calibration",
            "date": "2026-11-12T15:48:10Z",
            "before": 50.0,
            "after": 68.5,
            "applicable": True,
            "result": {"card": "alpha", "args": ["--pcie-frac", "0.35"]},
        }]), encoding="utf-8")

        code_about, about = self.ctrl.handle_get("/v1/strata/about")
        self.assertEqual(200, code_about)
        self.assertEqual("431591fc3f12", about["build"]["commit"])
        self.assertIn("os", about["hardware"])
        self.assertIsInstance(about["hardware"]["gpus"], list)

        code_models, body = self.ctrl.handle_get("/v1/strata/models")
        self.assertEqual(200, code_models)
        alpha_card = next(c for c in body["data"] if c["name"] == "alpha")
        self.assertEqual("fresh", alpha_card["calibration"]["state"])
        self.assertEqual(68.5, alpha_card["calibration"]["after"])
        self.assertEqual(50.0, alpha_card["calibration"]["before"])
        self.assertTrue(alpha_card["calibration"]["auto"])
        self.assertEqual(1, len(alpha_card["calibration"]["experiment"]["history"]))

        unmatched = {c["name"]: c for c in body["calibrated"]}
        self.assertIn("gemma-4-26B-A4B-it-Q8_0", unmatched)
        self.assertEqual("gemma4", unmatched["gemma-4-26B-A4B-it-Q8_0"]["profile"])

        # Toggle auto_recalibrate
        code_auto, auto_res = self.ctrl.handle_post("/v1/strata/models/calibrate/auto", {"name": "alpha", "on": False})
        self.assertEqual(200, code_auto)
        self.assertFalse(auto_res["auto"])
        _, after_auto = self.ctrl.handle_get("/v1/strata/models")
        self.assertFalse(next(c for c in after_auto["data"] if c["name"] == "alpha")["calibration"]["auto"])

        # Imported results cannot safely restore flags for a different engine.
        code_rst, rst_res = self.ctrl.handle_post("/v1/strata/models/calibrate", {"name": "alpha", "restore": "hist-1"})
        self.assertEqual(400, code_rst)
        self.assertIn("unsafe", rst_res["error"]["message"])
        code_can, can_res = self.ctrl.handle_post("/v1/strata/models/calibrate/cancel", {})
        self.assertEqual(200, code_can)
        self.assertFalse(can_res["cancelled"])

    def test_folders_add_repoint_mtp_remove_and_safe_delete(self):
        code, vols = self.ctrl.handle_post("/v1/strata/folders", {})
        self.assertEqual(200, code)
        self.assertTrue(any("path" in v for v in vols["volumes"]))

        code, listed = self.ctrl.handle_post("/v1/strata/folders", {"path": str(self.root)})
        self.assertEqual(200, code)
        self.assertTrue(any(e["name"] == "dl-models" and e["folder"] for e in listed["entries"]))

        code, mk = self.ctrl.handle_post("/v1/strata/folders/new", {"parent": str(self.models_dir), "name": "gamma-dir"})
        self.assertEqual(200, code)
        gamma_dir = Path(mk["path"])
        self.assertTrue(gamma_dir.is_dir())
        gguf_g = write_gguf_with_template(gamma_dir / "gamma-q4.gguf", arch="qwen4exp", name="Gamma")
        (gamma_dir / "mtp" / "rt").mkdir(parents=True)

        # Add local card
        code, added = self.ctrl.handle_post("/v1/strata/cards/add", {
            "folder": str(gamma_dir), "file": "gamma-q4.gguf", "name": "gamma-card",
        })
        self.assertEqual(200, code)
        self.assertEqual("gamma-card", added["name"])
        self.assertEqual(str(gamma_dir / "mtp" / "rt"), added["draft"]["path"])

        # Clear and re-set MTP draft
        code, cleared = self.ctrl.handle_post("/v1/strata/cards/mtp", {"name": "gamma-card", "clear": True})
        self.assertEqual(200, code)
        self.assertIsNone(cleared["draft"]["path"])
        code, reset_mtp = self.ctrl.handle_post("/v1/strata/cards/mtp", {"name": "gamma-card", "folder": str(gamma_dir)})
        self.assertEqual(200, code)
        self.assertEqual(str(gamma_dir / "mtp" / "rt"), reset_mtp["draft"]["path"])

        # Delete beta (inside downloads_root -> deletes files + card)
        code_beg, beg = self.ctrl.handle_post("/v1/strata/cards/delete/begin", {"name": "beta"})
        self.assertEqual(200, code_beg)
        code_bad, _ = self.ctrl.handle_post("/v1/strata/cards/delete", {
            "name": "beta", "code": "WRONG", "permanent": True,
        })
        self.assertEqual(403, code_bad)
        code_del, d_res = self.ctrl.handle_post("/v1/strata/cards/delete", {
            "name": "beta", "code": beg["code"], "permanent": True,
        })
        self.assertEqual(200, code_del)
        self.assertTrue(d_res["download_removed"])
        self.assertFalse(self.gguf_b.exists())
        self.assertFalse(self.cfg_b_path.exists())

        # Delete gamma-card cleanly or remove card keeping files on disk
        code_rm, rm_res = self.ctrl.handle_post("/v1/strata/cards/remove", {"name": "gamma-card"})
        self.assertEqual(200, code_rm)
        self.assertTrue(rm_res["removed"])
        self.assertTrue(gguf_g.exists())

    def test_companions_on_installed_card_preserve_model_when_cancelled(self):
        from unittest.mock import patch
        dest = self.models_dir / 'gyro'
        dest.mkdir()
        model = dest / 'model.gguf'
        model.write_bytes(self.gguf_a.read_bytes())
        cfg = json.loads(self.cfg_a_path.read_text())
        cfg['args'][cfg['args'].index('--native') + 1] = str(model)
        self.cfg_a_path.write_text(json.dumps(cfg))
        self.ctrl._catalog = [{'id': 'gyro', 'name': 'Gyro', 'repo': 'model/repo', 'engine': 'qwen',
            'revision': 'a' * 40, 'files': [{'path': 'model.gguf', 'size': 20, 'sha256': 'a' * 64}],
            'mmproj': {'repo': 'vision/repo', 'revision': 'b' * 40, 'path': 'mmproj.gguf', 'size': 42},
            'draft_layer': 'qwen3.8-flash-next-mtp'}]
        with patch('serve.strata_ui.threading.Thread'):
            code, response = self.ctrl.handle_post('/v1/strata/downloads/start',
                {'id': 'gyro', 'vision': True, 'mtp': True, 'companions_only': True, 'engine': 'internal'})
        self.assertEqual(200, code, response)
        self.assertTrue(self.ctrl._dl_states['gyro']['companions_only'])
        code, _ = self.ctrl.handle_post('/v1/strata/downloads/cancel', {'id': 'gyro'})
        self.assertEqual(200, code)
        self.assertTrue(model.is_file())

    def test_mtp_internal_fetch_verify_and_prepare_pipeline(self):
        from unittest.mock import patch
        import io
        mtp = self.ctrl._draft_layers['qwen3.8-flash-next-mtp']
        folder = self.models_dir / 'owned'
        folder.mkdir()
        self.ctrl._dl_states['x'] = {'state': 'downloading'}
        commands = []
        class Process:
            def __init__(self, cmd, **kwargs):
                commands.append(cmd)
                self.stdout = io.StringIO('MTP draft layer: 1.00 / 5.00 GB (20%)\n')
                if cmd[1].endswith('mtp_rt.py'):
                    rt = Path(cmd[cmd.index('--out') + 1])
                    rt.mkdir(parents=True, exist_ok=True)
                    for name in ('experts.bin', 'dense.bin', 'dense.txt'):
                        (rt / name).write_bytes(b'fixture')
            def wait(self): return 0
        with patch('serve.strata_ui.subprocess.Popen', Process):
            self.assertTrue(self.ctrl._prepare_mtp('x', 'model', folder, mtp))
        self.assertEqual(['mtp_fetch.py', 'mtp_fetch.py', 'mtp_pack.py', 'mtp_rt.py'],
                         [Path(cmd[1]).name for cmd in commands])
        self.assertEqual('verify', commands[1][2])
        self.assertTrue((folder / 'mtp/rt/draft_vocab.bin').is_file())
        self.assertTrue((folder / 'mtp/.keeference-mtp-ready').is_file())

    def test_mtp_does_not_overwrite_external_existing_files(self):
        out = self.models_dir / 'existing' / 'mtp'
        out.mkdir(parents=True)
        (out / 'user-file').write_text('keep')
        self.ctrl._dl_states['x'] = {'state': 'downloading'}
        with self.assertRaisesRegex(ValueError, 'not owned'):
            self.ctrl._prepare_mtp('x', 'model', out.parent, self.ctrl._draft_layers['qwen3.8-flash-next-mtp'])
        self.assertEqual('keep', (out / 'user-file').read_text())

    def test_catalog_offers_vision_from_mmproj_metadata(self):
        self.ctrl._catalog = [{'id': 'gyro', 'name': 'Gyro', 'repo': 'model/repo', 'family': 'gyro', 'engine': 'qwen',
                               'files': [{'path': 'model.gguf', 'size': 100}],
                               'mmproj': {'repo': 'vision/repo', 'revision': 'abc', 'path': 'mmproj.gguf', 'size': 42}}]
        card = self.ctrl.get_downloads()['data'][0]
        self.assertEqual(42, card['vision_bytes'])

    def test_downloads_companion_separately_and_wires_vision(self):
        from unittest.mock import patch
        dest = self.models_dir / 'vision-test'
        self.ctrl._dl_states['vision-test'] = {'state': 'downloading'}
        spec = {'repo': 'vision/repo', 'revision': 'pinned', 'path': 'mmproj.gguf'}
        with patch.object(self.ctrl, '_post_cards_add', return_value=(200, {'config': str(self.cfg_a_path)})), \
             patch.object(self.ctrl, '_vision_config', return_value={'exe': 'encoder', 'gpu': False}) as resolve:
            self.ctrl._run_download_worker('vision-test', 'test', 'model/repo', 'pinned',
                                           ['model.gguf'], dest, 'qwen', 4096, True, spec)
        self.assertEqual('ready', self.ctrl._dl_states['vision-test']['state'])
        projector = resolve.call_args.kwargs['projector_path']
        self.assertEqual('mmproj.gguf', projector.name)
        self.assertTrue(projector.is_file())
        self.assertFalse(json.loads(self.cfg_a_path.read_text())['vision']['gpu'])

    def test_vision_hash_mismatch_does_not_create_a_card(self):
        from unittest.mock import patch
        dest = self.models_dir / 'bad-vision'
        self.ctrl._dl_states['bad-vision'] = {'state': 'downloading'}
        spec = {'repo': 'vision/repo', 'revision': 'pinned', 'path': 'mmproj.gguf', 'sha256': '0' * 64}
        with patch.object(self.ctrl, '_post_cards_add') as create:
            self.ctrl._run_download_worker('bad-vision', 'test', 'model/repo', 'pinned',
                                           ['model.gguf'], dest, 'qwen', 4096, True, spec)
        self.assertEqual('failed', self.ctrl._dl_states['bad-vision']['state'])
        self.assertIn('SHA-256', self.ctrl._dl_states['bad-vision']['error'])
        create.assert_not_called()
        self.assertTrue((dest / 'model.gguf').exists())

    def test_card_preparation_failure_does_not_claim_download_ready(self):
        from unittest.mock import patch
        dest = self.models_dir / 'broken-prep'
        self.ctrl._dl_states['broken-prep'] = {'state': 'downloading'}
        with patch.object(self.ctrl, '_post_cards_add', return_value=(400, {'error': {'message': 'pack missing'}})):
            self.ctrl._run_download_worker('broken-prep', 'test', 'owner/repo', 'main',
                                           ['model.gguf'], dest, 'qwen', 4096, True)
        self.assertEqual('failed', self.ctrl._dl_states['broken-prep']['state'])
        self.assertIn('pack missing', self.ctrl._dl_states['broken-prep']['error'])
        self.assertTrue((dest / 'model.gguf').exists())

    def test_downloads_link_and_start_with_mock_hfdownloader(self):
        code, dl = self.ctrl.handle_get("/v1/strata/downloads")
        self.assertEqual(200, code)
        self.assertIn("disk", dl)
        self.assertGreaterEqual(len(dl["data"]), 30)

        code, link = self.ctrl.handle_post("/v1/strata/downloads/link", {
            "url": "https://huggingface.co/unsloth/Demo-GGUF/blob/main/Demo-IQ3_S.gguf",
            "profile": "qwen",
        })
        self.assertEqual(200, code)
        self.assertEqual("Demo-IQ3_S", link["confirm"]["name"])
        self.assertEqual(4096, link["confirm"]["size_bytes"])

        code, started = self.ctrl.handle_post("/v1/strata/downloads/start", {
            "url": "https://huggingface.co/unsloth/Demo-GGUF/blob/main/Demo-IQ3_S.gguf",
            "profile": "qwen",
        })
        self.assertEqual(200, code)
        dl_id = started["id"]

        # Wait up to 3 s for background mock hfdownloader thread to complete
        state = ""
        for _ in range(60):
            _, cur = self.ctrl.handle_get("/v1/strata/downloads")
            row = next((r for r in cur["data"] if r["id"] == dl_id), None)
            if row and row["state"] == "ready":
                state = row["state"]
                break
            time.sleep(0.05)
        self.assertEqual("ready", state)

        # Verify card was auto-created and discovered
        _, models = self.ctrl.handle_get("/v1/strata/models")
        self.assertIn(dl_id, [c["name"] for c in models["data"]])

    def test_native_inkling_card_options_keep_engine_specific_flags(self):
        drafter = self.models_dir / 'draft.gguf'
        drafter.touch()
        xq = {'runtime': 'xolotl-inkling-xq', 'gpu': 0,
              'args': ['--context', '262144', '--kv-type', 'k8v4', '--dspark', str(drafter)],
              'env': {'XOLOTL_INKLING_PARK_PREFIXES': '1'}}
        updated = self.ctrl._apply_native_inkling_options(xq, {
            'max_context': 131072, 'kv': 'q8_0', 'thinking': 'medium', 'native_prefill_chunk': 1024,
            'temperature': 0.7, 'mtp': False, 'dspark_adaptive': True, 'dspark_max': 3})
        self.assertEqual(0, updated['gpu'])
        self.assertEqual(['--context', '131072', '--kv-type', 'q8_0', '--ubatch', '1024'], updated['args'])
        self.assertEqual('1', updated['env']['XOLOTL_INKLING_PARK_PREFIXES'])
        self.assertEqual('3', updated['env']['XOLOTL_DSPARK_MAXD'])
        self.assertIn('--dspark', self.ctrl._apply_native_inkling_options(updated, {'mtp': True})['args'])
        sq = {'runtime': 'strata-inkling-native', 'gpu': [0, 1], 'layer_split': 'auto',
              'args': ['--gpus', '2', '--layer-split', 'auto', '--max-context', '262144', '--kv', 'k8v4']}
        updated = self.ctrl._apply_native_inkling_options(sq, {'kv': 'fp16', 'native_prefill_chunk': 384})
        self.assertEqual([0, 1], updated['gpu'])
        self.assertEqual('auto', updated['layer_split'])
        self.assertEqual(['--kv', 'fp16', '--chunk', '384'], updated['args'][-4:])
        with self.assertRaises(ValueError):
            self.ctrl._apply_native_inkling_options(sq, {'kv': 'q8_0'})
        with self.assertRaises(ValueError):
            self.ctrl._apply_native_inkling_options(xq, {'dspark_max': 8})

    def test_maya_ik2_card_options(self):
        draft = self.models_dir / 'mtp.safetensors'
        draft.touch()
        cfg = {'runtime': 'maya-ik2', 'arch': 'inkling2_loop', 'cwd': str(self.models_dir),
               'args': ['--model', 'm.gguf', '--max-context', '262144', '--chunk', '2048', '--draft', str(draft)],
               'env': {'IK2_KV': 'fp8', 'IK2_DRAFT_CTX': '65536', 'IK2_BATCH_PREFILL': '1'},
               'vision': {'exe': 'maya-vision', 'gpu': True, 'cuda_device': 1}}
        from serve import server, strata_ui
        self.assertEqual('inkling-maya', strata_ui._profile_for_cfg(cfg))
        opts = {o['name']: o for o in self.ctrl._native_inkling_options(cfg)}
        self.assertEqual(('fp8', 65536, True, 8, 5), (opts['kv']['value'], opts['draft_ctx']['value'],
                                                       opts['batch_prefill']['value'],
                                                       opts['park_conversations']['value'],
                                                       opts['draft_width']['value']))
        self.assertEqual('speed', opts['mtp']['tab'])
        self.assertNotIn('tab', opts['kv'])
        off = self.ctrl._apply_native_inkling_options(cfg, {'mtp': False, 'kv': 'f16', 'draft_width': 3,
                                                            'max_context': 344064, 'native_prefill_chunk': 512})
        self.assertNotIn('--draft', off['args'])
        self.assertEqual(str(draft), off['maya_disabled_draft'])
        self.assertEqual(['--model', 'm.gguf', '--max-context', '344064', '--chunk', '512'], off['args'])
        self.assertNotIn('IK2_KV', off['env'])
        self.assertEqual('3', off['env']['IK2_DRAFT_WIDTH'])
        on = self.ctrl._apply_native_inkling_options(off, {'mtp': True})
        self.assertEqual(['--draft', str(draft)], on['args'][-2:])
        with self.assertRaises(ValueError):
            self.ctrl._apply_native_inkling_options(cfg, {'draft_width': 9})
        self.assertNotIn('--vision', server.engine_args(cfg))

    def test_inkling_template_is_fixed(self):
        cfg = self.ctrl.configs_dir / 'keefer-ink-fixed.json'
        cfg.write_text(json.dumps({'runtime': 'maya-ik2', 'arch': 'inkling2', 'model_name': 'ink-fixed',
                                   'args': ['--model', 'm.gguf']}))
        entry = {'id': 'ink-fixed', 'config': str(cfg)}
        self.ctrl._find_entry = lambda name: entry
        code, body = self.ctrl._post_cards_template({'name': 'ink-fixed'})
        self.assertEqual((200, True, 'builtin'), (code, body['fixed'], body['mode']))
        with self.assertRaises(ValueError):
            self.ctrl._post_cards_template({'name': 'ink-fixed', 'mode': 'embedded'})

    def test_maya_ik2_pictures_device_choice(self):
        cfg = {'runtime': 'maya-ik2', 'args': ['--model', 'm.gguf', '--max-context', '262144'],
               'env': {'IK2_KV': 'fp8', 'GGML_VK_VISIBLE_DEVICES': '0'}, 'vision_device': 'igpu',
               'vision': {'exe': 'vk/maya-vision', 'mmproj': 'mm.gguf', 'model': 'm.gguf', 'gpu': True, 'max_tokens': 1024},
               'vision_devices': [
                   {'id': 'igpu', 'label': 'Radeon 780M (Vulkan)', 'exe': 'vk/maya-vision', 'gpu': True, 'vk_device': 0},
                   {'id': 'cuda1', 'label': 'RTX 5070 Ti (CUDA)', 'exe': 'cu/maya-vision', 'gpu': True, 'cuda_device': 1},
                   {'id': 'cpu', 'label': 'CPU', 'exe': 'cu/maya-vision'}]}
        opt = {o['name']: o for o in self.ctrl._native_inkling_options(cfg)}['vision']
        self.assertEqual(['igpu', 'cuda1', 'cpu', 'off'], opt['choices'])
        self.assertEqual('igpu', opt['value'])
        cu = self.ctrl._apply_native_inkling_options(cfg, {'vision': 'cuda1'})
        self.assertEqual({'exe': 'cu/maya-vision', 'mmproj': 'mm.gguf', 'model': 'm.gguf', 'gpu': True,
                          'max_tokens': 1024, 'cuda_device': 1}, cu['vision'])
        self.assertNotIn('GGML_VK_VISIBLE_DEVICES', cu['env'])
        cpu = self.ctrl._apply_native_inkling_options(cu, {'vision': 'cpu'})
        self.assertEqual({'exe': 'cu/maya-vision', 'mmproj': 'mm.gguf', 'model': 'm.gguf', 'gpu': False}, cpu['vision'])
        off = self.ctrl._apply_native_inkling_options(cpu, {'vision': 'off'})
        self.assertNotIn('vision', off)
        self.assertEqual('off', {o['name']: o for o in self.ctrl._native_inkling_options(off)}['vision']['value'])
        back = self.ctrl._apply_native_inkling_options(off, {'vision': 'igpu'})
        self.assertEqual('0', back['env']['GGML_VK_VISIBLE_DEVICES'])
        self.assertEqual('vk/maya-vision', back['vision']['exe'])
        self.assertNotIn('vision_disabled', back)

    def test_xq_speed_tab_exposes_engine_switches(self):
        drafter = self.models_dir / 'draft.gguf'
        drafter.touch()
        xq = {'runtime': 'xolotl-inkling-xq', 'args': ['--context', '262144', '--dspark', str(drafter)],
              'env': {'XOLOTL_INKLING_PARK_PREFIXES': '1'}}
        speed = {o['name']: o for o in self.ctrl._native_inkling_options(xq) if o.get('tab') == 'speed'}
        for name in ('mtp', 'dspark_adaptive', 'dspark_max', 'dspark_window', 'dspark_tau', 'dspark_sampled',
                     'park_conversations', 'device_logits', 'attn_even_splits', 'attn_max_split'):
            self.assertIn(name, speed)
        self.assertTrue(speed['park_conversations']['value'])
        self.assertEqual(32768, speed['dspark_window']['value'])
        updated = self.ctrl._apply_native_inkling_options(xq, {
            'dspark_window': 8192, 'dspark_tau': 0.5, 'dspark_sampled': False, 'park_conversations': False,
            'device_logits': True, 'attn_max_split': 256})
        self.assertEqual({'XOLOTL_DSPARK_WINDOW': '8192', 'XOLOTL_DSPARK_TAU': '0.5', 'XOLOTL_SPEC_SAMPLED': '0',
                          'XOLOTL_INKLING_DECATTN_MAXSPLIT': '256'}, updated['env'])
        back = {o['name']: o['value'] for o in self.ctrl._native_inkling_options(updated)}
        self.assertEqual((8192, 0.5, False, False), (back['dspark_window'], back['dspark_tau'],
                                                    back['dspark_sampled'], back['park_conversations']))
        with self.assertRaises(ValueError):
            self.ctrl._apply_native_inkling_options(xq, {'dspark_window': 1000})
        no_draft = {'runtime': 'xolotl-inkling-xq', 'args': ['--context', '32768'], 'env': {}}
        names = {o['name'] for o in self.ctrl._native_inkling_options(no_draft)}
        self.assertNotIn('dspark_window', names)
        self.assertIn('device_logits', names)

    def test_xq_pinned_link_card_and_add_vision(self):
        runtime = self.ctrl.configs_dir / 'inkling-xq-runtime.json'
        exe = Path(self.ctrl._hf_bin)
        tok = write_tok(self.models_dir / 'tok-xq')
        (tok / 'tokenizer.json').write_text('{}')
        runtime.write_text(json.dumps({'exe': str(exe), 'tokenizer': str(tok)}))
        url = ('https://huggingface.co/IndrasMirror/Inkling-2-Mini-XQ-Uncensored/resolve/main/'
               'Inkling-2-Mini-XQ-Uncensored.gguf?download=true')
        _, downloads = self.ctrl.handle_get('/v1/strata/downloads')
        self.assertIn('inkling-xq', [p['key'] for p in downloads['profiles']])
        code, data = self.ctrl.handle_post('/v1/strata/downloads/link', {'url': url, 'profile': 'inkling-xq'})
        self.assertEqual(200, code, data)
        self.assertEqual(639348512, data['confirm']['vision_bytes'])
        self.assertEqual('3af7a115d6a0a6d082cc95a8475930bfe2e3f55b', data['confirm']['commit'])
        bad, _ = self.ctrl.handle_post('/v1/strata/downloads/link', {
            'url': url.replace('/main/', '/other/'), 'profile': 'inkling-xq'})
        self.assertEqual(400, bad)
        dest = self.models_dir / 'inkling-2-mini-xq'
        model = write_gguf_with_template(dest / 'Inkling-2-Mini-XQ-Uncensored.gguf', arch='inkling2_loop')
        self.ctrl._install_xq_card(model, None, None)
        card = self.ctrl.configs_dir / 'keefer-inkling-2-mini-xq.json'
        cfg = json.loads(card.read_text())
        self.assertNotIn('vision', cfg)
        projector = dest / 'mmproj-Inkling-2-Mini-XQ-Uncensored-F16.gguf'
        projector.touch()
        self.ctrl._install_xq_card(model, projector, str(card))
        cfg = json.loads(card.read_text())
        self.assertTrue(cfg['vision']['in_engine'])
        self.assertIn(str(projector), cfg['args'])
        self.assertEqual(0, cfg['gpu'])
        self.assertEqual('available', UI._models.describe(card)['status'])
        projector.unlink()
        self.assertIn('projector is missing', UI._models.describe(card)['problem'])

    @staticmethod
    def _pin(file: Path, path: str, **extra) -> dict:
        import hashlib
        data = file.read_bytes()
        return {"path": path, "as": file.name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest(), **extra}

    def _inkling_row(self) -> dict:
        """A small pinned Inkling row whose maya files are already in their download folder: the built-in
        downloader only checks their SHA-256 (no network) before the card is made."""
        dest = self.models_dir / "ink-maya"
        model = write_gguf_with_template(dest / "Inkling-2-Mini-UD-Q4_K_XL.gguf", arch="inkling2")
        (dest / "mmproj-BF16.gguf").write_bytes(b"projector" * 10)
        (dest / "mtp.safetensors").write_bytes(b"drafter" * 20)
        return {"id": "ink", "name": "Inkling 2 Mini", "family": "inkling2", "repo": "unsloth/Inkling-2-Mini-GGUF",
                "revision": "a" * 40,
                "engines": [{"id": "maya-ik2", "label": "maya"}, {"id": "xolotl-inkling-xq", "label": "Xolotl"}],
                "variants": [
                    {"id": "ink-maya", "engine": "maya-ik2", "quant": "UD-Q4_K_XL", "arch": "inkling2", "verified": True,
                     "files": [self._pin(model, "Old_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file")],
                     "mmproj": self._pin(dest / "mmproj-BF16.gguf", "Old_Support/mmproj-BF16.gguf_file"),
                     "drafter": self._pin(dest / "mtp.safetensors", "mtp.safetensors",
                                          repo="thinkingmachines/Inkling-2-Mini", revision="b" * 40)},
                    {"id": "ink-xolotl", "engine": "xolotl-inkling-xq", "quant": "UD-IQ2_XXS", "arch": "inkling2_loop",
                     "verified": False,
                     "files": [{"path": "Inkling-2-Mini-UD-IQ2_XXS.gguf", "size": 10, "sha256": "c" * 64}]}]}

    def _maya_runtime_file(self) -> Path:
        exe = Path(self.ctrl._hf_bin)
        tok = write_tok(self.models_dir / "tok-maya")
        (self.ctrl.configs_dir / "maya-ik2-runtime.json").write_text(json.dumps({
            "exe": str(exe), "tokenizer": str(tok), "gpu": 0,
            "env": {"IK2_KV": "fp8", "IK2_DRAFT_WIDTH": "8", "GGML_VK_VISIBLE_DEVICES": "0", "OTHER": "x"},
            "vision_devices": [{"id": "igpu", "label": "iGPU (Vulkan)", "exe": str(exe), "gpu": True, "vk_device": 0},
                               {"id": "cpu", "label": "CPU", "exe": str(exe)}],
            "vision_device": "igpu", "sampling": {"temperature": 0.7, "top_p": 0.95}}))
        return exe

    def test_inkling_variant_set_up_makes_a_maya_card_with_drafter_and_vision(self):
        self.ctrl._catalog = [self._inkling_row()]
        self._maya_runtime_file()
        _, downloads = self.ctrl.handle_get("/v1/strata/downloads")
        row = next(r for r in downloads["data"] if r["id"] == "ink")
        views = {v["id"]: v for v in row["variants"]}
        self.assertEqual(("installed", "", True), (views["ink-maya"]["state"], views["ink-maya"]["have"],
                                                  views["ink-maya"]["runnable"]))
        self.assertFalse(views["ink-xolotl"]["runnable"])
        self.assertEqual({"maya-ik2": True, "xolotl-inkling-xq": False}, {e["id"]: e["available"] for e in row["engines"]})

        code, body = self.ctrl.handle_post("/v1/strata/downloads/start",
                                           {"id": "ink-xolotl", "engine": "internal", "create_card": True})
        self.assertEqual(400, code, body)            # no Xolotl Inkling build on this PC: says so, downloads nothing
        code, body = self.ctrl.handle_post("/v1/strata/downloads/start",
                                           {"id": "ink-maya", "engine": "internal", "vision": True, "mtp": True})
        self.assertEqual(200, code, body)
        for _ in range(200):
            if self.ctrl._dl_states["ink-maya"]["state"] in ("ready", "failed"):
                break
            time.sleep(0.05)
        self.assertEqual("ready", self.ctrl._dl_states["ink-maya"]["state"], self.ctrl._dl_states["ink-maya"])

        dest = self.models_dir / "ink-maya"
        card = self.ctrl.configs_dir / "keefer-ink-maya.json"
        cfg = json.loads(card.read_text())
        self.assertEqual(("maya-ik2", "inkling2", "ink-maya"), (cfg["runtime"], cfg["arch"], cfg["model_name"]))
        self.assertEqual(str(dest / "Inkling-2-Mini-UD-Q4_K_XL.gguf"), cfg["args"][cfg["args"].index("--model") + 1])
        self.assertEqual(str(dest / "mtp.safetensors"), cfg["args"][cfg["args"].index("--draft") + 1])
        self.assertEqual({"IK2_KV": "fp8", "IK2_DRAFT_WIDTH": "8", "GGML_VK_VISIBLE_DEVICES": "0"}, cfg["env"])
        self.assertEqual(("igpu", str(dest / "mmproj-BF16.gguf")), (cfg["vision_device"], cfg["vision"]["mmproj"]))
        self.assertEqual(0.7, cfg["sampling"]["temperature"])
        self.assertEqual("available", UI._models.describe(card)["status"], UI._models.describe(card))

        _, downloads = self.ctrl.handle_get("/v1/strata/downloads")
        row = next(r for r in downloads["data"] if r["id"] == "ink")
        self.assertEqual(("ink-maya", "ink-maya", "downloaded"), (row["variant"], row["have_card"], row["have"]))

        _, models = self.ctrl.handle_get("/v1/strata/models")
        view = next(c for c in models["data"] if c["name"] == "ink-maya")
        self.assertEqual(("DSpark drafter", str(dest / "mtp.safetensors"), True, True),
                         (view["draft"]["label"], view["draft"]["path"], view["draft"]["enabled"], view["draft"]["exists"]))
        sizes = {f["role"]: f["bytes"] for f in view["files"]}
        self.assertEqual({"model", "vision", "draft"}, set(sizes))
        self.assertEqual((90, 140), (sizes["vision"], sizes["draft"]))
        self.assertEqual((dest / "Inkling-2-Mini-UD-Q4_K_XL.gguf").stat().st_size, sizes["model"])

    def test_inkling_drafter_shows_and_is_pointed_per_engine(self):
        self.ctrl._catalog = [self._inkling_row()]
        self._maya_runtime_file()
        dest = self.models_dir / "ink-maya"
        self.ctrl._install_inkling_card(self.ctrl._catalog[0]["variants"][0], dest / "Inkling-2-Mini-UD-Q4_K_XL.gguf",
                                        projector=None, drafter=dest / "mtp.safetensors")
        card = self.ctrl.configs_dir / "keefer-ink-maya.json"
        # drafting off on Speed keeps the file: Files still shows it, marked off
        cfg = self.ctrl._apply_native_inkling_options(json.loads(card.read_text()), {"mtp": False})
        card.write_text(json.dumps(cfg))
        _, models = self.ctrl.handle_get("/v1/strata/models")
        draft = next(c for c in models["data"] if c["name"] == "ink-maya")["draft"]
        self.assertEqual((str(dest / "mtp.safetensors"), False), (draft["path"], draft["enabled"]))

        other = self.models_dir / "drafters" / "mtp-v2.safetensors"
        other.parent.mkdir()
        other.write_bytes(b"x" * 8)
        (other.parent / "wrong.gguf").write_bytes(b"x")
        code, body = self.ctrl.handle_post("/v1/strata/cards/mtp", {"name": "ink-maya", "folder": str(other.parent),
                                                                   "file": "wrong.gguf"})
        self.assertEqual(400, code, body)
        code, body = self.ctrl.handle_post("/v1/strata/cards/mtp", {"name": "ink-maya", "folder": str(other.parent),
                                                                   "file": other.name})
        self.assertEqual(200, code, body)
        self.assertEqual((str(other), True), (body["draft"]["path"], body["draft"]["enabled"]))
        cfg = json.loads(card.read_text())
        self.assertEqual(str(other), cfg["args"][cfg["args"].index("--draft") + 1])
        self.assertNotIn("maya_disabled_draft", cfg)
        code, body = self.ctrl.handle_post("/v1/strata/cards/mtp", {"name": "ink-maya", "clear": True})
        self.assertEqual((200, None), (code, body["draft"]["path"]))
        self.assertNotIn("--draft", json.loads(card.read_text())["args"])
        _, listing = self.ctrl.handle_post("/v1/strata/folders", {"path": str(other.parent)})
        self.assertIn("mtp-v2.safetensors", [e["name"] for e in listing["entries"]])

    def test_inkling_xolotl_variant_card_fits_its_context_to_the_file(self):
        runtime = self.ctrl.configs_dir / "inkling-xq-runtime.json"
        tok = write_tok(self.models_dir / "tok-xq")
        (tok / "tokenizer.json").write_text("{}")
        runtime.write_text(json.dumps({"exe": str(Path(self.ctrl._hf_bin)), "tokenizer": str(tok)}))
        dest = self.models_dir / "ink-xolotl"
        model = write_gguf_with_template(dest / "Inkling-2-Mini-UD-IQ2_XXS.gguf", arch="inkling2_loop")
        projector = dest / "mmproj-F16.gguf"
        projector.write_bytes(b"p")
        variant = {"id": "ink-xolotl", "engine": "xolotl-inkling-xq", "quant": "UD-IQ2_XXS", "arch": "inkling2_loop"}
        self.assertEqual("ink-xolotl", self.ctrl._install_inkling_card(variant, model, projector=projector, drafter=None))
        card = self.ctrl.configs_dir / "keefer-ink-xolotl.json"
        cfg = json.loads(card.read_text())
        self.assertEqual(("xolotl-inkling-xq", "262144", str(projector)),
                         (cfg["runtime"], cfg["args"][cfg["args"].index("--context") + 1],
                          cfg["args"][cfg["args"].index("--mmproj") + 1]))
        self.assertTrue(cfg["vision"]["in_engine"])
        self.assertEqual("available", UI._models.describe(card)["status"], UI._models.describe(card))
        rtx3090 = 24145 << 20       # measured 01.12: Q4_K_XL 15.95 GiB of weights + 3.74 GiB of state at 256K
        self.assertEqual([262144, 262144, 32768], [UI.StrataUIController._xolotl_context(b, rtx3090)
                                                    for b in (13934408416, 17629760736, 22867452896)])
        self.assertEqual(65536, UI.StrataUIController._xolotl_context(13934408416, 16 << 30))
        other = write_gguf_with_template(self.models_dir / "elsewhere" / model.name, arch="inkling2_loop")
        with self.assertRaisesRegex(ValueError, "different card"):
            self.ctrl._install_inkling_card(variant, other, projector=None, drafter=None)

    def test_inkling_llama_variant_shares_the_quant_folder_and_needs_two_gpus(self):
        dest = self.models_dir / "ink-q8"
        model = write_gguf_with_template(dest / "Inkling-2-Mini-UD-Q8_K_XL.gguf", arch="inkling2_loop")
        (dest / "mmproj-F16.gguf").write_bytes(b"projector")
        pin = {"path": "Inkling-2-Mini-UD-Q8_K_XL.gguf", **{k: v for k, v in self._pin(model, "x").items()
                                                            if k in ("size", "sha256")}}
        proj = self._pin(dest / "mmproj-F16.gguf", "Old_Support/mmproj-F16.gguf_file")
        self.ctrl._catalog = [{"id": "ink", "name": "Inkling 2 Mini", "family": "inkling2", "repo": "u/r",
                               "revision": "a" * 40, "engines": [{"id": "xolotl-inkling-xq"}, {"id": "inkling-llama"}],
                               "variants": [{"id": f"ink-{e}", "engine": e, "quant": "UD-Q8_K_XL", "folder": "ink-q8",
                                             "files": [pin], "mmproj": proj}
                                            for e in ("xolotl-inkling-xq", "inkling-llama")]}]
        server = self.models_dir / "llama" / "llama-server"
        server.parent.mkdir()
        server.write_text("#!/bin/sh\n")
        server.chmod(0o755)
        (self.ctrl.configs_dir / "inkling-llama-runtime.json").write_text(json.dumps(
            {"exe": str(server), "lib_dirs": [str(server.parent)]}))
        self.ctrl._gpus_cache = [{"index": 0}]
        _, downloads = self.ctrl.handle_get("/v1/strata/downloads")
        row = next(r for r in downloads["data"] if r["id"] == "ink")
        views = {v["engine"]: v for v in row["variants"]}
        self.assertEqual("installed", views["inkling-llama"]["state"])        # the shared folder already has them
        self.assertFalse(views["inkling-llama"]["runnable"])
        self.assertIn("shows 1", views["inkling-llama"]["note"])
        code, body = self.ctrl.handle_post("/v1/strata/downloads/start", {"id": "ink-inkling-llama"})
        self.assertEqual(400, code, body)
        self.assertIn("two NVIDIA GPUs", body["error"]["message"])

        self.ctrl._gpus_cache = [{"index": 0}, {"index": 1}]
        code, body = self.ctrl.handle_post("/v1/strata/downloads/start", {"id": "ink-inkling-llama", "vision": True})
        self.assertEqual(200, code, body)
        for _ in range(200):
            if self.ctrl._dl_states["ink-inkling-llama"]["state"] in ("ready", "failed"):
                break
            time.sleep(0.05)
        self.assertEqual("ready", self.ctrl._dl_states["ink-inkling-llama"]["state"], self.ctrl._dl_states)
        card = self.ctrl.configs_dir / "keefer-ink-inkling-llama.json"
        cfg = json.loads(card.read_text())
        self.assertEqual(("inkling-llama", "inkling2_loop", ["--model", str(model)], str(dest / "mmproj-F16.gguf")),
                         (cfg["runtime"], cfg["arch"], cfg["args"], cfg["inkling_mmproj"]))
        self.assertEqual(([str(server.parent)], ["0", "1"], 262144),
                         (cfg["lib_dirs"], cfg["inkling_cuda_devices"], cfg["inkling_context"]))
        self.assertEqual("available", UI._models.describe(card)["status"], UI._models.describe(card))
        _, models = self.ctrl.handle_get("/v1/strata/models")
        view = next(c for c in models["data"] if c["name"] == "ink-inkling-llama")
        self.assertIsNone(view["draft"])
        self.assertEqual({"model", "vision"}, {f["role"] for f in view["files"]})

        # cancelling a transfer into a shared folder removes its partial file, never the other engine's files
        part = dest / "Inkling-2-Mini-UD-Q8_K_XL.gguf.keeference.part"
        part.write_bytes(b"partial")
        self.ctrl._dl_states["ink-xolotl-inkling-xq"] = {"state": "downloading", "dest": str(dest)}
        self.ctrl._dl_active = {"id": "ink-xolotl-inkling-xq"}
        code, _ = self.ctrl.handle_post("/v1/strata/downloads/cancel", {"id": "ink-xolotl-inkling-xq"})
        self.assertEqual(200, code)
        self.assertFalse(part.exists())
        self.assertTrue(model.is_file() and (dest / "mmproj-F16.gguf").is_file())

    def test_inkling_custom_link_and_pasted_command_download_without_card(self):
        repo = "unsloth/Inkling-2-Mini-GGUF"
        filename = "Inkling-2-Mini-UD-Q8_K_XL.gguf"
        uri = f"hf://{repo}/{filename}"
        _, catalog = self.ctrl.handle_get("/v1/strata/downloads")
        model = next(row for row in catalog["data"] if row["id"] == "inkling-2-mini")
        self.assertEqual({"maya-ik2", "xolotl-inkling-xq", "inkling-llama"}, {e["id"] for e in model["engines"]})
        self.assertFalse(any(e["available"] for e in model["engines"]))   # no engine build in these configs
        maya = [v for v in model["variants"] if v["engine"] == "maya-ik2"]
        self.assertEqual([("UD-Q4_K_XL", 17629759456, True)], [(v["quant"], v["size_bytes"], v["verified"]) for v in maya])
        xolotl = [v for v in model["variants"] if v["engine"] == "xolotl-inkling-xq"]
        self.assertEqual(10, len(xolotl))
        self.assertIn(22867452896, [v["size_bytes"] for v in xolotl])
        llama = [v for v in model["variants"] if v["engine"] == "inkling-llama"]
        self.assertEqual(["UD-Q8_K_XL"], [v["quant"] for v in llama if v["verified"]])
        self.assertIn("two NVIDIA GPUs", next(e for e in model["engines"] if e["id"] == "inkling-llama")["note"])
        self.assertTrue(all(not v["runnable"] and v["internal_only"] for v in model["variants"]))
        self.assertEqual("inkling2", next(r for r in catalog["data"] if r["id"] == "inkling-2-mini-xq")["group"])

        for url in (uri, f"hf download {uri}", f"https://huggingface.co/{repo}/blob/main/{filename}"):
            with self.subTest(url=url):
                code, body = self.ctrl.handle_post("/v1/strata/downloads/link", {"url": url})
                self.assertEqual(200, code, body)
                offer = body["confirm"]
                self.assertEqual(repo, offer["repo"])
                self.assertEqual([{"path": filename, "size": 4096}], offer["files"])
                self.assertFalse(offer["runnable"])

        code, body = self.ctrl.handle_post("/v1/strata/downloads/start", {"url": uri, "profile": "qwen"})
        self.assertEqual(400, code, body)
        code, body = self.ctrl.handle_post("/v1/strata/downloads/start", {"url": f"hf download {uri}"})
        self.assertEqual(200, code, body)
        dl_id = body["id"]
        for _ in range(60):
            if self.ctrl._dl_states[dl_id]["state"] in ("installed", "failed"):
                break
            time.sleep(0.05)
        self.assertEqual("installed", self.ctrl._dl_states[dl_id]["state"])
        self.assertTrue((self.models_dir / dl_id / filename).is_file())
        _, models = self.ctrl.handle_get("/v1/strata/models")
        self.assertNotIn(dl_id, [card["name"] for card in models["data"]])

    def test_hf_uri_parsing_and_part_validation(self):
        self.assertEqual(("owner/repo", "refs/pr/7", "folder/model.gguf"),
                         UI._parse_hf_url("hf://owner/repo@refs%2Fpr%2F7/folder/model.gguf"))
        for invalid in ("https://huggingface.co.example/owner/repo/file.gguf",
                        "hf://owner/repo/%2e%2e/file.gguf", "hf://owner/repo",
                        "hf download hf://owner/repo/file.gguf --local-dir /tmp"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                UI._parse_hf_url(invalid)
        with self.assertRaisesRegex(ValueError, "same Hugging Face repository and revision"):
            UI._custom_download_source({"url": "hf://owner/repo/a.gguf",
                                        "extra_urls": ["hf://owner/repo@other/b.gguf"]})

    def test_inkling_architecture_cannot_be_added_as_a_native_card(self):
        path = write_gguf_with_template(self.models_dir / "renamed.gguf", arch="inkling2")
        code, body = self.ctrl.handle_post("/v1/strata/cards/add", {
            "folder": str(path.parent), "file": path.name, "profile": "qwen",
        })
        self.assertEqual(400, code, body)
        self.assertIn("Downloads > Inkling 2 Mini", body["error"]["message"])

    def test_config_and_folder_sharing_persistence(self):
        code, cfg = self.ctrl.handle_post("/v1/strata/config", {})
        self.assertEqual(200, code)
        self.assertTrue(cfg["editable"])
        keys = {s["key"]: s for s in cfg["settings"]}
        self.assertIn("pull.connections", keys)
        self.assertIn("listener.port", keys)

        code, updated = self.ctrl.handle_post("/v1/strata/config/settings", {
            "values": {"pull.connections": 4, "logging.engine_output": True, "listener.port": 9955},
        })
        self.assertEqual(200, code)
        ukeys = {s["key"]: s["value"] for s in updated["settings"]}
        self.assertEqual(4, ukeys["pull.connections"])
        self.assertTrue(ukeys["logging.engine_output"])
        self.assertEqual(9955, ukeys["listener.port"])

        code, sh = self.ctrl.handle_post("/v1/strata/folders/sharing", {"shared": False, "network": False})
        self.assertEqual(200, code)
        self.assertFalse(sh["shared"])
        self.assertFalse(sh["network"])


@unittest.skipUnless(HAVE_SERVER, "serve.server needs jinja2 and regex")
class ServerHttpTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)
        self.addCleanup(self.dir.cleanup)

        self.configs = self.root / "configs"
        self.configs.mkdir()
        self.models_dir = self.root / "dl-models"
        self.models_dir.mkdir()
        self.tok = write_tok(self.root / "tok")
        self.engine_bin = self.root / "fake-engine"
        self.engine_bin.write_text("#!/bin/sh\n", encoding="utf-8")

        self.gguf_a = write_gguf_with_template(self.root / "a.gguf", arch="qwen4exp", name="Alpha")
        self.cfg_a = {
            "exe": str(self.engine_bin), "cwd": str(self.root),
            "args": ["--native", str(self.gguf_a), "--max-context", "32768"],
            "model_name": "alpha", "display_name": "Alpha", "arch": "qwen4exp",
            "tokenizer": str(self.tok),
        }
        self.cfg_a_path = self.configs / "strata-alpha.json"
        self.cfg_a_path.write_text(json.dumps(self.cfg_a), encoding="utf-8")

        self.gguf_b = write_gguf_with_template(self.root / "b.gguf", arch="qwen4exp", name="Beta")
        self.cfg_b_path = self.configs / "strata-beta.json"
        self.cfg_b_path.write_text(json.dumps({
            "exe": str(self.engine_bin), "cwd": str(self.root),
            "args": ["--native", str(self.gguf_b), "--max-context", "16384"],
            "model_name": "beta", "display_name": "Beta", "arch": "qwen4exp",
            "tokenizer": str(self.tok),
        }), encoding="utf-8")

        tpl = S.ChatTemplate(Path(S.__file__).parent / "chat_template.jinja")
        tok_a, _, _ = S.model_tokenizer(self.cfg_a, strict=True)
        self.eng = Engine("alpha", max_context=32768)
        self.svc = S.Service(self.eng, tok_a, tpl, model_name="alpha")
        self.svc.model_arch = "qwen4exp"
        self.svc.config_path = str(self.cfg_a_path)
        self.svc.strata_ui.bind(self.cfg_a_path)
        self.svc.strata_ui._cal_dir = self.root / "calibration"
        self.svc.hybrid = H.Hybrid(self.cfg_a_path, root=self.configs, switcher=self.svc._switch_to)

        self._orig_start = S.start_model
        S.start_model = lambda cfg, tok, **kw: {
            "cfg": cfg, "engine": Engine(cfg.get("model_name") or "beta", max_context=32768),
            "vision": None, "sampling_defaults": {}, "effort_end": [],
            "groups": None, "split": None, "env": {}, "lazy": False, "exe": cfg["exe"],
        }
        self.addCleanup(setattr, S, "start_model", self._orig_start)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), S.make_handler(self.svc))
        self.port = self.httpd.server_port
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self._stop)

    def _stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def _get_raw(self, path: str) -> tuple[int, str, bytes]:
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=10) as r:
            return r.status, r.headers.get("Content-Type", ""), r.read()

    def _req(self, path: str, body: dict | None = None, content_type: str | None = "application/json") -> tuple[int, dict]:
        data = None if body is None else json.dumps(body).encode("utf-8")
        hdrs = {}
        if body is not None and content_type:
            hdrs["Content-Type"] = content_type
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=data,
            headers=hdrs,
            method="GET" if body is None else "POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8"))

    def test_inkling_card_switches_and_serves_chat(self):
        engine = self.root / "llama-server"
        engine.write_text(f"#!{sys.executable}\n" + '''
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
args = sys.argv[1:]
assert args[args.index('--device')+1] == 'CUDA0,CUDA1'
assert args[args.index('--tensor-split')+1] == '40,60'
assert os.environ['CUDA_VISIBLE_DEVICES'] == '0,1'
name = args[args.index('--alias')+1]

class Handler(BaseHTTPRequestHandler):
    def respond(self, obj=None, sse=False):
        assert self.headers['Authorization'] == 'Bearer ' + os.environ['LLAMA_API_KEY']
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream' if sse else 'application/json')
        self.end_headers()
        if sse:
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"PONG"}}]}\\n\\ndata: [DONE]\\n\\n')
        else:
            self.wfile.write(json.dumps(obj).encode())
    def do_GET(self):
        self.respond({'data': [{'id': name}]})
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        assert self.path == '/v1/chat/completions' and req['model'] == name
        if req.get('stream'):
            assert req['timings_per_token'] is True
        self.respond({'choices': [{'message': {'content': 'PONG'}}],
                      'usage': {'prompt_tokens': 25, 'completion_tokens': 5},
                      'timings': {'cache_n': 10, 'prompt_n': 15, 'prompt_ms': 30,
                                  'predicted_n': 5, 'predicted_ms': 50, 'predicted_per_second': 100}}, req.get('stream'))

print('offloaded 49/49 layers to GPU', flush=True)
print('CUDA0 model buffer size = 12043.02 MiB', flush=True)
if name == 'inkling-2-mini':
    print('CUDA1 model buffer size = 8870.26 MiB', flush=True)
HTTPServer(('127.0.0.1', int(args[args.index('--port')+1])), Handler).serve_forever()
''', encoding="utf-8")
        engine.chmod(0o700)
        gguf = write_gguf_with_template(self.root / "Inkling.gguf", arch="inkling2_loop", name="Inkling 2 Mini")
        cfg = {"exe": str(engine), "args": ["--model", str(gguf)], "arch": "inkling2_loop",
               "runtime": "inkling-llama", "model_name": "inkling-2-mini"}
        (self.configs / "keefer-inkling.json").write_text(json.dumps(cfg))
        (self.configs / "keefer-one-gpu.json").write_text(json.dumps({**cfg, "model_name": "broken-inkling"}))
        self.svc.switch_on_request = True
        fake_start = S.start_model
        S.start_model = lambda config, tok, **kw: (self._orig_start if config.get("runtime") else fake_start)(config, tok, **kw)
        self.addCleanup(lambda: getattr(self.svc.engine, "close", lambda: None)())

        _, models = self._req("/v1/strata/models")
        card = next(c for c in models["data"] if c["name"] == "inkling-2-mini")
        self.assertEqual(("inkling2", ""), (card["profile"], card["error"]))
        self.assertEqual({"thinking", "temperature", "top_p", "top_k", "min_p", "max_context", "kv"},
                         {option["name"] for option in card["options"]})
        code, payload = self._req("/v1/strata/models/start", {"name": "broken-inkling"})
        self.assertEqual(503, code, payload)
        self.assertIn("both CUDA", payload["error"]["message"])
        self.assertEqual("alpha", self.svc.model)
        self.assertTrue(self.svc.loaded())

        path = "/v1/chat/completions"
        body = {"model": "inkling-2-mini", "messages": [{"role": "user", "content": "PONG"}]}
        code, reply = self._req(path, body)
        self.assertEqual(200, code, reply)
        self.assertEqual("PONG", reply["choices"][0]["message"]["content"])
        child = self.svc.engine
        self.assertEqual((12043.02, 8870.26), child.placement_mib)
        for _ in range(100):
            if self.svc.history:
                break
            time.sleep(0.01)
        self.assertEqual((25, 10, 5, 100), tuple(self.svc.history[-1][k] for k in
                         ('prompt_tokens', 'reused', 'output_tokens', 'decode_tok_s')))
        self.assertEqual(100, self.svc.last_timings['predicted_per_second'])
        code, _ = self._req("/v1/strata/models/start", {
            "name": "inkling-2-mini", "options": {"temperature": 0.25, "thinking": "low"}})
        self.assertEqual(200, code)
        self.assertIs(child, self.svc.engine)
        self.assertEqual({"temperature": 0.25, "thinking": "low"}, child.generation)
        payload = S.inkling_compat.chat_payload({"temperature": 1.1}, "inkling-2-mini", child.generation)
        self.assertEqual(1.1, payload["temperature"])
        self.assertEqual("low", payload["chat_template_kwargs"]["reasoning_effort"])
        code, _ = self._req("/v1/strata/models/start", {
            "name": "inkling-2-mini", "options": {"top_k": -1}})
        self.assertEqual(400, code)
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps({**body, "stream": True}).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=5) as reply:
            self.assertIn(b"data: [DONE]", reply.read())
        code, _ = self._req(path, {**body, "messages": [{"content": [{"type": "image_url"}]}]})
        self.assertEqual(400, code)
        code, _ = self._req("/v1/messages", body)
        self.assertEqual(400, code)
        code, result = self._req("/v1/strata/models/start", {
            "name": "inkling-2-mini", "options": {"max_context": 262144, "kv": "auto"}})
        self.assertEqual(200, code, result)
        self.assertFalse(child.alive())
        self.assertEqual((262144, "q8_0", 16), (self.svc.engine.max_context, self.svc.engine.kv,
                                                self.svc.engine.microbatch))
        child = self.svc.engine
        code, _ = self._req("/v1/strata/models/start", {"name": "alpha"})
        self.assertEqual(200, code)
        self.assertFalse(child.alive())

    def test_web_ui_served_and_routes_work(self):
        st, _ct, raw = self._get_raw("/")
        self.assertEqual(200, st)
        html = raw.decode("utf-8")
        self.assertIn('id="tab-btn-models"', html)
        self.assertIn('id="tab-btn-settings"', html)

        st_js, ct_js, raw_js = self._get_raw("/web/models-ui.js")
        self.assertEqual(200, st_js)
        self.assertIn("javascript", ct_js.lower())
        self.assertIn("KeeFerenceModelsUI", raw_js.decode("utf-8"))

        code, body = self._req("/v1/strata/models")
        self.assertEqual(200, code)
        self.assertEqual("alpha", body["running"])

        code, dl = self._req("/v1/strata/downloads")
        self.assertEqual(200, code)
        self.assertGreaterEqual(len(dl["data"]), 30)

        # _own_page refuses POST without application/json
        bad_code, _ = self._req("/v1/strata/models/pin", {"name": "beta"}, content_type="text/plain")
        self.assertIn(bad_code, (403, 415))

        code_pin, pin = self._req("/v1/strata/models/pin", {"name": "beta"})
        self.assertEqual(200, code_pin)
        self.assertEqual("beta", pin["pinned"])

        code_sw, sw = self._req("/v1/strata/models/start", {"name": "beta", "options": {"kv": "q4_0"}})
        self.assertEqual(200, code_sw)
        self.assertEqual("beta", sw["running"])
        self.assertEqual("beta", self.svc.model)

        code_stop, stopped = self._req("/v1/strata/models/stop", {})
        self.assertEqual(200, code_stop)
        self.assertEqual("stopped", stopped["state"])
        self.assertFalse(self.svc.loaded())

        code_tpl, tpl = self._req("/v1/strata/cards/template", {"name": "alpha"})
        self.assertEqual(200, code_tpl)
        self.assertTrue(tpl["available"])

        code_about, about = self._req("/v1/strata/about")
        self.assertEqual(200, code_about)
        self.assertIn("hardware", about)
        self.assertIn("os", about["hardware"])


if __name__ == "__main__":
    unittest.main()
