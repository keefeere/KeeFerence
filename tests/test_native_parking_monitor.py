import os, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine" / "xolotl"))
from serve import server


class NativeParkingMonitorTests(unittest.TestCase):
    def poll(self, lines):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "engine.log")
        Path(p).write_text("".join(l + "\n" for l in lines))
        return server.ConvCacheLog().poll(p, 0)

    def test_maya_slots_lines(self):
        st = self.poll([
            "ik2 slots: kept a conversation of 31379 tokens (0.56 GiB) in 288 ms; 1 kept, 0.56 GiB",
            "ik2 slots: kept a conversation of 2968 tokens (0.17 GiB) in 44 ms; 2 kept, 0.73 GiB",
            "ik2 slots: back to a conversation of 31379 tokens in 346 ms",
            "ik2 slots: kept a conversation of 5000 tokens (0.2 GiB) in 50 ms; 2 kept, 0.80 GiB",
            "ik2 slots: a conversation of 300000 tokens not kept (no RAM for 5.00 GiB)",
        ])
        self.assertEqual((2, 3, 1, 0, 1), (st["parked"], st["parks"], st["restores"], st["evictions"], st["skipped"]))
        self.assertEqual(int(0.80 * (1 << 30)), st["bytes"])
        self.assertEqual(("parked", 5000), (st["last_event"], st["last_tokens"]))

    def test_xq_prefix_lines(self):
        st = self.poll([
            "xolotl-inkling: prefix-cache result=empty input=text prompt=30 reused=0 resident_common=0 snapshots=0->1",
            "xolotl-inkling: restored parked text prefix (8192 tokens)",
            "xolotl-inkling: prefix-cache result=restored input=text prompt=9000 reused=8192 snapshots=1->2",
        ])
        self.assertEqual((2, 2, 1), (st["parked"], st["parks"], st["restores"]))

    def test_view_and_card_settings(self):
        maya = {"runtime": "maya-ik2", "env": {"IK2_SLOT_KEEP": "4"}, "reasoning_loop_recovery": "wrap"}
        self.assertEqual({"slots": 4, "budget_mib": None}, server.park_info(maya))
        self.assertEqual({}, server.park_info({"runtime": "maya-ik2", "env": {"IK2_SLOT_KEEP": "0"}}))
        self.assertEqual(2, server.park_info({"runtime": "xolotl-inkling-xq",
                                              "env": {"XOLOTL_INKLING_PARK_PREFIXES": "1"}})["slots"])
        self.assertEqual({}, server.park_info({"args": []}))
        v = server.conversation_cache_view({}, [], {}, {"parked": 1, "bytes": 5}, server.park_info(maya))
        self.assertTrue(v["enabled"])
        self.assertEqual(4, v["slots"])
        self.assertFalse(server.conversation_cache_view({}, [], {}, {}, {})["enabled"])


if __name__ == "__main__":
    unittest.main()
