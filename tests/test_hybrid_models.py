"""#38, phase A step 1: the model registry (`engine/xolotl/serve/models.py`) on synthetic configs.

No GPU, no network, no jinja2: `serve.models` is stdlib + `tools/gguf_reader.py` only. Checked here is what
switching is later built on: one launch config's entry, statuses, exact resolution of a requested name.
"""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine" / "xolotl"))

from serve import models as M  # noqa: E402

GGUF_MAGIC = 0x46554747
T_STRING, T_UINT32 = 8, 4


def _string(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _meta(key: str, kind: int, value) -> bytes:
    if kind == T_STRING:
        return _string(key) + struct.pack("<I", kind) + _string(value)
    return _string(key) + struct.pack("<I", kind) + struct.pack("<I", value)


def write_gguf(path: Path, *, arch="qwen4exp", name="Swift 1.5", size_label="35B-A3B", context=262144,
               split_count: int = 1) -> Path:
    """A minimal valid GGUF v3: header and metadata, zero tensors (the reader does not touch tensors)."""
    entries = [
        _meta("general.architecture", T_STRING, arch),
        _meta("general.name", T_STRING, name),
        _meta("general.size_label", T_STRING, size_label),
        _meta(f"{arch}.context_length", T_UINT32, context),
        _meta(f"{arch}.block_count", T_UINT32, 48),
    ]
    if split_count > 1:
        entries.append(_meta("split.count", T_UINT32, split_count))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<I", GGUF_MAGIC) + struct.pack("<IQQ", 3, 0, len(entries)) + b"".join(entries))
    return path


class Fixture(unittest.TestCase):
    """A directory that looks like an installation: `strata-<model>.json` + engine + tokenizer + GGUF."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)
        self.addCleanup(self.dir.cleanup)
        self.model = self.root / "models" / "swift-1.5-iq3_s.gguf"
        self.tokenizer = self.root / "tokenizer"
        self.tokenizer.mkdir()
        (self.tokenizer / "vocab.json").write_text("{}", encoding="utf-8")
        self.engine = self.root / "xolotl-engine"
        self._ready = False

    def config(self, name="swift-1.5", *, aliases=None, arch="qwen4exp", with_model=True, with_engine=True,
               flag="--native", pack=True):
        if with_engine and not self.engine.exists():
            self.engine.write_text("#!/bin/sh\n", encoding="utf-8")
        args = [str(self.engine), flag, str(self.model), "--max-context", "262144"]
        if pack and flag == "--native":
            args[1:1] = ["--pack", str(self.root / "packs" / name)]               # weights + pack, as in Xolotl
        if not with_engine:
            args[0] = str(self.root / "no-such-engine")
        cfg = {"exe": args[0], "args": args[1:], "cwd": str(self.root), "model_name": name,
               "tokenizer": str(self.tokenizer), "arch": arch}
        if aliases:
            cfg["aliases"] = aliases
        path = self.root / f"strata-{name}.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        return path


class EmptyArgsTests(Fixture):
    """A config without arguments (seen in the wild: display_name is set, `args: []`) is not a model."""

    def test_a_config_that_names_no_model_is_unavailable(self):
        path = self.root / "strata-stub.json"
        path.write_text(json.dumps({"exe": str(self.engine), "args": [], "cwd": str(self.root),
                                    "model_name": "stub", "tokenizer": str(self.tokenizer)}), encoding="utf-8")
        self.engine.write_text("#!/bin/sh\n", encoding="utf-8")
        e = M.describe(path)
        self.assertEqual("unavailable", e["status"])
        self.assertIn("names no model", e["problem"])


class PackConfigTests(Fixture):
    """Xolotl names the weights `--native` next to `--pack` (PolyStrata uses `--model`): the registry reads both conventions."""

    def test_a_pack_config_reports_the_pack_and_the_weights(self):
        write_gguf(self.model)
        e = M.describe(self.config(flag="--native", pack=True))
        self.assertEqual(str(self.model), e["path"])
        self.assertEqual(str(self.root / "packs" / "swift-1.5"), e["pack"])
        self.assertEqual("available", e["status"], e["problem"])

    def test_the_old_model_flag_still_works(self):
        write_gguf(self.model)
        e = M.describe(self.config(flag="--model", pack=False))
        self.assertEqual(str(self.model), e["path"])
        self.assertIsNone(e["pack"])

    def test_split_pack_config_populates_params_mtp_and_memory_from_pack_manifest(self):
        write_gguf(self.model, arch="qwen4exp", size_label="512x56B", split_count=2)
        pack_dir = self.root / "packs" / "swift-1.5"
        pack_dir.mkdir(parents=True, exist_ok=True)
        with (pack_dir / "dense.bin").open("wb") as f:
            f.truncate(1_500_000_000)
        (pack_dir / "conversions.json").write_text(json.dumps({
            "source_shards": [
                {"name": "part1.gguf", "size": 42_000_000_000},
                {"name": "part2.gguf", "size": 41_700_000_000},
            ]
        }), encoding="utf-8")
        cfg_path = self.config(flag="--native", pack=True)
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["args"].extend(["--mtp", str(pack_dir)])
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        e = M.describe(cfg_path)
        self.assertEqual("available", e["status"], e["problem"])
        self.assertEqual("200B", e["params_total"])
        self.assertEqual("10B", e["params_active"])
        self.assertTrue(e["mtp"])
        self.assertEqual(83.7, e["ram_gb"])
        self.assertEqual({"least": 2.5, "all": 84.7}, e["vram_gb"])


class DescribeTests(Fixture):
    def test_missing_split_shard_is_not_available(self):
        first = self.model.parent / 'split-00001-of-00002.gguf'
        first.parent.mkdir(parents=True, exist_ok=True)
        write_gguf(first)
        p = self.config()
        cfg = json.loads(p.read_text())
        idx = cfg['args'].index('--native')
        cfg['args'][idx + 1] = str(first)
        p.write_text(json.dumps(cfg))
        self.assertIn('shard is missing', M.describe(p)['problem'])
        write_gguf(first.parent / 'split-00002-of-00002.gguf')
        self.assertEqual('available', M.describe(p)['status'])

    def test_missing_vision_is_unavailable_until_disabled_or_restored(self):
        write_gguf(self.model)
        p = self.config()
        cfg = json.loads(p.read_text())
        enc = self.root / 'vision'
        enc.write_text('encoder')
        projector = self.root / 'mmproj.gguf'
        cfg['vision'] = {'exe': str(enc), 'mmproj': str(projector), 'model': str(self.model)}
        p.write_text(json.dumps(cfg))
        entry = M.describe(p)
        self.assertEqual('unavailable', entry['status'])
        self.assertIn('vision mmproj is missing', entry['problem'])
        projector.write_bytes(b'projector')
        self.assertEqual('available', M.describe(p)['status'])
        projector.unlink()
        cfg.pop('vision')
        p.write_text(json.dumps(cfg))
        self.assertEqual('available', M.describe(p)['status'])

    def test_a_complete_config_is_available_with_the_facts_of_the_file(self):
        write_gguf(self.model)
        e = M.describe(self.config(aliases="sw, swift-15"))
        self.assertIsNotNone(e)
        self.assertEqual("available", e["status"], e["problem"])
        self.assertEqual("swift-1.5", e["id"])
        self.assertEqual("Swift 1.5", e["display_name"])
        self.assertEqual("qwen4exp", e["backend"])
        self.assertEqual(262144, e["context"])
        self.assertEqual(["sw", "swift-15"], e["aliases"])
        self.assertEqual(("35B", "3B"), (e["params_total"], e["params_active"]))
        self.assertFalse(e["needs_prep"])

    def test_a_missing_model_file_is_needs_prep_not_broken(self):
        e = M.describe(self.config(with_model=False))                      # the GGUF is not written
        self.assertEqual("unavailable", e["status"])
        self.assertTrue(e["needs_prep"])
        self.assertIn("model file is missing", e["problem"])

    def test_a_missing_engine_is_needs_prep(self):
        write_gguf(self.model)
        e = M.describe(self.config(with_engine=False))
        self.assertEqual("unavailable", e["status"])
        self.assertTrue(e["needs_prep"])
        self.assertIn("engine is missing", e["problem"])

    def test_an_unreadable_file_is_broken_not_needs_prep(self):
        self.model.parent.mkdir(parents=True, exist_ok=True)
        self.model.write_bytes(b"not a gguf at all")
        e = M.describe(self.config())
        self.assertEqual("unavailable", e["status"])
        self.assertFalse(e["needs_prep"])
        self.assertIn("cannot be read", e["problem"])

    def test_a_family_the_engine_does_not_run_is_unavailable(self):
        write_gguf(self.model, arch="mysterynet", name="Mystery")
        original = M._families
        M._families = lambda: {"qwen4exp": "qwen3.8-flash-next"}
        try:
            e = M.describe(self.config(arch=None))        # the config declares nothing: trust the file
        finally:
            M._families = original
        self.assertEqual("unavailable", e["status"])
        self.assertIn("no engine in this build", e["problem"])

    def test_a_config_and_a_file_that_disagree_says_so(self):
        write_gguf(self.model, arch="qwen35moe")
        original = M._families
        M._families = lambda: {"qwen4exp": "x", "qwen35moe": "y"}
        try:
            e = M.describe(self.config(arch="qwen4exp"))
        finally:
            M._families = original
        self.assertEqual("unavailable", e["status"])
        self.assertIn("the file is 'qwen35moe'", e["problem"])

    def test_a_file_that_is_not_a_run_config_is_not_a_model(self):
        junk = self.root / "strata-junk.json"
        junk.write_text('{"not": "a run config"}', encoding="utf-8")
        self.assertIsNone(M.describe(junk))


class DiscoverTests(Fixture):
    def test_two_configs_of_one_name_the_newer_file_wins(self):
        import os
        import time
        write_gguf(self.model)
        first = self.config()
        os.utime(first, (time.time() - 100, time.time() - 100))
        second = self.root / "strata-swift-1.5-second.json"
        second.write_text(first.read_text(encoding="utf-8"), encoding="utf-8")
        found = M.discover(self.root)
        self.assertEqual(1, len(found))
        self.assertEqual(str(second), found[0]["config"])

    def test_discover_scans_the_configs_folder_too(self):
        write_gguf(self.model)
        self.config("in-configs")
        cfgs = self.root / "configs"
        cfgs.mkdir()
        (self.root / "strata-in-configs.json").rename(cfgs / "strata-in-configs.json")
        self.assertEqual(["in-configs"], [e["id"] for e in M.discover(self.root)])

    def test_discover_finds_keefer_prefixed_configs_in_configs_dir(self):
        write_gguf(self.model)
        cfgs = self.root / "configs"
        cfgs.mkdir()
        src = self.config("alpha")
        data = json.loads(src.read_text(encoding="utf-8"))
        data.pop("model_name", None)
        src.unlink()
        (cfgs / "keefer-alpha.json").write_text(json.dumps(data), encoding="utf-8")
        (cfgs / "keefer-alpha.shared-settings.json").write_text("{}", encoding="utf-8")
        self.assertEqual(["alpha"], [e["id"] for e in M.discover(self.root)])

    def test_a_control_registry_problem_overrides_the_local_answer(self):
        write_gguf(self.model)
        e = M.describe(self.config(), problem="the tokenizer is not installed", needs_prep=True)
        self.assertEqual("unavailable", e["status"])
        self.assertTrue(e["needs_prep"])
        self.assertEqual("the tokenizer is not installed", e["problem"])


class NamingTests(Fixture):
    def setUp(self):
        super().setUp()
        write_gguf(self.model)
        self.config("swift-1.5", aliases="sw, swift-15")
        self.config("swift-2.0")
        self.config("glm-flash")
        self.models = M.discover(self.root)

    def test_resolve_is_exact_name_alias_or_config(self):
        self.assertEqual("swift-1.5", M.resolve(self.models, "SWIFT-1.5")["id"])
        self.assertEqual("swift-1.5", M.resolve(self.models, "swift-15")["id"])
        self.assertEqual("swift-1.5", M.resolve(self.models, "strata-swift-1.5")["id"])
        self.assertEqual("glm-flash", M.resolve(self.models, " glm-flash ")["id"])

    def test_resolve_never_takes_a_part_of_a_name(self):
        self.assertIsNone(M.resolve(self.models, "swift"))                  # two prefixes: deliberately nobody's
        self.assertIsNone(M.resolve(self.models, "glm"))
        self.assertIsNone(M.resolve(self.models, ""))
        self.assertIsNone(M.resolve(self.models, None))

    def test_find_takes_the_one_name_that_contains_what_was_typed(self):
        self.assertEqual("glm-flash", M.find(self.models, "glm")["id"])
        self.assertEqual("swift-1.5", M.find(self.models, "1.5")["id"])
        self.assertIsNone(M.find(self.models, "swift"))                     # two: no guessing
        self.assertIsNone(M.find(self.models, "no-such-model"))

    def test_line_shows_the_size_quant_and_context(self):
        one = M.line(M.resolve(self.models, "swift-1.5"), current="swift-1.5")
        self.assertTrue(one.startswith("*"))
        for word in ("35B-A3B", "qwen4exp", "context 262144"):
            self.assertIn(word, one)


if __name__ == "__main__":
    unittest.main()
