"""Family selection and model inventory merging."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from keeference.catalog import Catalog  # noqa: E402
from keeference.dispatcher import Dispatcher  # noqa: E402

FAMILIES = {
    "xolotl": {
        "id": "xolotl",
        "engine": "xolotl",
        "model_name": "qwen3.8-flash-next-iq3_s",
        "aliases": ["xol", "qwen"],
        "port": 9938,
    },
    "llama": {"id": "llama", "engine": "llama.cpp", "aliases": ["llama.cpp"], "port": 8183},
}


def make_disp(families=FAMILIES, default="xolotl"):
    reg = {"families": families, "default_family": default}
    return Dispatcher(reg, Path("/tmp/keeference-tests"))


class RoutingTest(unittest.TestCase):
    def test_exact_family_key(self):
        self.assertEqual(make_disp().family_for_model("llama"), "llama")

    def test_alias(self):
        self.assertEqual(make_disp().family_for_model("xol"), "xolotl")

    def test_model_name(self):
        self.assertEqual(make_disp().family_for_model("Qwen3.8-Flash-Next-IQ3_S"), "xolotl")

    def test_path_prefixed_id(self):
        self.assertEqual(make_disp().family_for_model("ggml-org/models/llama.cpp"), "llama")

    def test_substring_match(self):
        self.assertEqual(make_disp().family_for_model("my-xolotl-fork"), "xolotl")

    def test_none_goes_to_default_when_nothing_runs(self):
        self.assertEqual(make_disp().family_for_model(None), "xolotl")

    def test_declared_catalog_id_selects_family(self):
        d = make_disp()
        d.catalog.refresh("llama", ["some-random.gguf"])
        self.assertEqual(d.family_for_model("some-random.gguf"), "llama")

    def test_unknown_name_goes_to_default(self):
        self.assertEqual(make_disp().family_for_model("totally-unknown"), "xolotl")

    def test_empty_aliases_never_match_everything(self):
        """With an empty alias list an unrelated name must fall through to the default, never hijack a family."""
        fams = {"llama": {"id": "llama", "engine": "llama.cpp", "aliases": [], "port": 8183},
                "xolotl": {"id": "xolotl", "engine": "xolotl", "aliases": ["x"], "port": 8184}}
        d = make_disp(fams, default="llama")
        self.assertEqual(d.family_for_model("qqq"), "llama")
        self.assertEqual(d.family_for_model("x"), "xolotl")


class CatalogTest(unittest.TestCase):
    def test_declared_only(self):
        c = Catalog({"a": {"id": "a", "models": ["m2", "m1"]}})
        self.assertEqual(c.ids("a"), ["m1", "m2"])
        self.assertEqual(c.source("a"), "declared")

    def test_merge_dedup_and_order(self):
        c = Catalog({"a": {"id": "a", "model_name": "m1"}})
        c.refresh("a", ["m2", "m1"])
        self.assertEqual(c.ids("a"), ["m1", "m2"])
        self.assertEqual(c.source("a"), "declared+backend")

    def test_backend_only(self):
        c = Catalog({"a": {"id": "a"}})
        c.refresh("a", ["z"])
        self.assertEqual(c.ids("a"), ["z"])
        self.assertEqual(c.source("a"), "backend")

    def test_unknown_family_is_not_invented(self):
        c = Catalog({"a": {"id": "a"}})
        self.assertEqual(c.ids("a"), [])
        self.assertEqual(c.source("a"), "unknown")


class StatusTest(unittest.TestCase):
    def test_inventory_lists_declared_models_per_family(self):
        fams = {
            "xolotl": {"id": "xolotl", "engine": "xolotl", "model_name": "m-xol", "aliases": ["xol"], "port": 1},
            "llama": {"id": "llama", "engine": "llama.cpp", "models": ["a.gguf", "b.gguf"], "aliases": [], "port": 2},
        }
        inv = make_disp(fams).inventory()
        ids = {(row["id"], row["engine"]) for row in inv["data"]}
        self.assertEqual(ids, {("m-xol", "xolotl"), ("a.gguf", "llama.cpp"), ("b.gguf", "llama.cpp")})
        self.assertFalse(any(row["resident"] for row in inv["data"]))

    def test_status_reports_nothing_resident(self):
        st = make_disp().status()
        self.assertIsNone(st["active_family"])
        self.assertFalse(st["families"]["xolotl"]["resident"])


if __name__ == "__main__":
    unittest.main()
