"""The Monitor's engine share: per-process VRAM/GPU load (NVML), CPU and disk reads (psutil), and cards after a switch."""
import unittest
from types import SimpleNamespace
from unittest import mock

from serve import telemetry as T


class FakeNvml(T._Nvml):
    def __init__(self, mem, util):
        self.lib, self.dev, self._m, self._u = object(), object(), mem, util

    def proc_mem(self):
        return self._m

    def proc_util(self, window_s=2.0):
        return self._u


class EngineShare(unittest.TestCase):
    def telemetry(self, gpus, pids):
        t = T.Telemetry.__new__(T.Telemetry)
        t.gpus, t.pids, t.ps, t._io_prev, t._cpu_procs = gpus, (lambda: pids), None, {}, {}
        return t

    def test_vram_and_load_count_only_the_engine_processes(self):
        t = self.telemetry([(0, FakeNvml({10: 20 << 30, 99: 1 << 30}, {10: 70, 99: 25}))], {10})
        s = {}
        t._engine_share(s)
        self.assertEqual(s["eng_gpu_mem_used"], 20 << 30)
        self.assertEqual(s["eng_gpu_util"], 70)
        self.assertNotIn("eng_cpu", s)                    # no psutil: no CPU/disk share

    def test_nvml_without_answers_leaves_the_share_unknown(self):
        t = self.telemetry([(0, FakeNvml(None, None))], {10})
        s = {}
        t._engine_share(s)
        self.assertEqual(s, {})

    def test_cpu_and_disk_share_from_psutil(self):
        proc = mock.Mock()
        proc.cpu_percent.return_value = 160.0
        proc.io_counters.side_effect = [SimpleNamespace(read_bytes=0), SimpleNamespace(read_bytes=10 << 20)]
        proc.children.return_value = []
        ps = SimpleNamespace(Process=lambda pid: proc, Error=Exception)
        t = self.telemetry([], {10})
        t.ps = ps
        with mock.patch.object(T.os, "cpu_count", return_value=16), \
                mock.patch.object(T.time, "monotonic", side_effect=[100.0, 101.0]):
            s = {}
            t._engine_share(s)
            t._engine_share(s)
        self.assertAlmostEqual(s["eng_cpu"], 10.0)        # 160% of one thread = 10% of 16
        self.assertAlmostEqual(s["eng_disk_read_mb"], 10.0)

    def test_proc_memory_splits_own_ram_from_file_pages(self):
        import os
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(f"{d}/42")
            with open(f"{d}/42/status", "w") as f:
                f.write("Name:\tstrata-poly\nVmRSS:\t 12000 kB\nRssAnon:\t 2000 kB\nRssFile:\t 9000 kB\n"
                        "RssShmem:\t 1000 kB\nVmSwap:\t 5 kB\n")
            self.assertEqual(T.proc_memory(42, d), (3000 << 10, 9000 << 10, 5 << 10))
            os.makedirs(f"{d}/7")
            with open(f"{d}/7/status", "w") as f:
                f.write("Name:\tkthreadd\n")             # a kernel thread: no Rss lines
            self.assertIsNone(T.proc_memory(7, d))
            self.assertIsNone(T.proc_memory(8, d))

    def test_engine_ram_share_from_proc(self):
        proc = mock.Mock()
        proc.cpu_percent.return_value = 0.0
        proc.io_counters.return_value = SimpleNamespace(read_bytes=0)
        proc.children.return_value = []
        t = self.telemetry([], {10, 11})
        t.ps = SimpleNamespace(Process=lambda pid: proc, Error=Exception)
        mem = {10: (3 << 30, 9 << 30, 0), 11: (1 << 30, 1 << 20, 1 << 20)}
        with mock.patch.object(T, "proc_memory", lambda pid: mem[pid]):
            s = {}
            t._engine_share(s)
        self.assertEqual(s["eng_ram_used"], 4 << 30)
        self.assertEqual(s["eng_ram_file"], (9 << 30) + (1 << 20))
        self.assertEqual(s["eng_swap"], 1 << 20)

    def test_a_failing_gpu_read_keeps_the_host_figures(self):
        class Broken:
            def ok(self):
                return True

            def read(self):
                raise RuntimeError("driver hiccup")
        t = self.telemetry([(0, Broken())], set())
        t.gpu, t.extra, t._disk = Broken(), None, lambda: (1.0, 2.0)
        t.fallback = SimpleNamespace(cpu=lambda: 12.0, ram=lambda: (1, 2))
        s = t.sample()
        self.assertEqual((s["cpu"], s["ram_used"], s["disk_read_mb"]), (12.0, 1, 1.0))
        self.assertNotIn("gpu_util", s)

    def test_set_gpus_follows_the_model(self):
        t = T.Telemetry.__new__(T.Telemetry)
        import threading
        t.lock, t.amd, t.static = threading.Lock(), False, {}
        a, b = FakeNvml({}, {}), FakeNvml({}, {})
        a.name = b.name = lambda: "card"
        t.gpus, t.gpu = [(0, a), (1, b)], a
        with mock.patch.object(T, "gpu_reader", lambda i, amd=False: a):
            t.set_gpus(0, [0])
        self.assertEqual([i for i, _ in t.gpus], [0])
        self.assertEqual(t.static["gpu_count"], 1)


if __name__ == "__main__":
    unittest.main()
