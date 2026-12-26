#!/usr/bin/env python3
"""Keep the running engine's hot model pages in RAM (mlock), so memory pressure (a game) cannot evict them.

Qwen4 on PolyStrata maps its PLE n-gram table (per_layer_token_embd.weight, ~13 GiB) from the GGUF and reads rows of it
for every token; under memory pressure the kernel drops those file pages and the engine reads them from disk again
(seen: ~50 MB/s, decode down by a third).  This locks the byte range of the chosen tensors in the page cache that the
engine's own map shares.  The experts in VRAM need nothing here.

Self-contained on purpose (no imports from the repository): it is meant to run as root from a root-owned copy.
--follow-engine: every --interval seconds look at the running `strata-poly --serve` and lock its model's tensors; a
model switch unlocks the old file, no engine unlocks everything.  A lock is not taken while MemAvailable would fall
under --keep-free-gib.
"""
from __future__ import annotations

import argparse
import ctypes
import mmap
import os
import signal
import struct
import sys
import time

GGUF_MAGIC = 0x46554747
SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
libc = ctypes.CDLL("libc.so.6", use_errno=True)
libc.mlock.argtypes = libc.munlock.argtypes = libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
MAP_FAILED = ctypes.c_void_p(-1).value
PAGE = os.sysconf("SC_PAGE_SIZE")


def log(*a):
    print("[pin]", *a, flush=True)


def tensors(path):
    """[(name, absolute start, size)] from a GGUF v3 header; sizes from the next tensor's offset."""
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size

        def rd(fmt):
            n = struct.calcsize(fmt)
            b = f.read(n)
            if len(b) != n:
                raise ValueError("header ends early")
            return struct.unpack(fmt, b)

        def rstr():
            (n,) = rd("<Q")
            if n > 1 << 20:
                raise ValueError("string too long")
            return f.read(n).decode("utf-8", "replace")

        def skip_value(t):
            if t == 8:
                (n,) = rd("<Q")
                f.seek(n, 1)
            elif t == 9:
                et, cnt = rd("<IQ")
                if et == 8:
                    for _ in range(cnt):
                        (n,) = rd("<Q")
                        f.seek(n, 1)
                elif et in SCALAR:
                    f.seek(cnt * SCALAR[et], 1)
                else:
                    raise ValueError(f"array of type {et}")
            elif t in SCALAR:
                f.seek(SCALAR[t], 1)
            else:
                raise ValueError(f"value type {t}")

        magic, version, nt, nkv = rd("<IIQQ")
        if magic != GGUF_MAGIC or version != 3:
            raise ValueError("not a GGUF v3 file")
        align = 32
        for _ in range(nkv):
            key = rstr()
            (t,) = rd("<I")
            if key == "general.alignment" and t == 4:
                (align,) = rd("<I")
                if not 1 <= align <= 1 << 20 or align & (align - 1):   # a damaged file must not stop the service
                    raise ValueError(f"bad general.alignment {align}")
            else:
                skip_value(t)
        infos = []
        for _ in range(nt):
            name = rstr()
            (nd,) = rd("<I")
            f.seek(8 * nd, 1)
            _, off = rd("<IQ")
            infos.append((off, name))
        data = (f.tell() + align - 1) // align * align
    infos.sort()
    out = []
    for i, (off, name) in enumerate(infos):
        end = infos[i + 1][0] if i + 1 < len(infos) else size - data
        out.append((name, data + off, end - off))
    return out


def mem_available():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    return 0


class Pin:
    def __init__(self, path, patterns, keep_free):
        self.path, self.maps = path, []
        picked = [t for t in tensors(path) if any(p in t[0] for p in patterns)]
        self.size = sum(s for _, _, s in picked)
        if not picked:
            log(f"{os.path.basename(path)}: no tensor matches {patterns}; nothing to lock")
            return
        if mem_available() - self.size < keep_free:
            raise MemoryError(f"{self.size / 2**30:.1f} GiB would leave under {keep_free / 2**30:.0f} GiB available")
        fd = os.open(path, os.O_RDONLY)
        try:
            for name, start, size in picked:
                a = start // PAGE * PAGE
                length = start + size - a
                addr = libc.mmap(None, length, mmap.PROT_READ, mmap.MAP_SHARED, fd, a)
                if addr in (None, MAP_FAILED):
                    e = ctypes.get_errno()
                    raise OSError(e, f"mmap {name}: {os.strerror(e)}")
                t0 = time.time()
                if libc.mlock(addr, length) != 0:          # faults the pages in: one read of the range from disk
                    e = ctypes.get_errno()
                    libc.munmap(addr, length)
                    raise OSError(e, f"mlock {name}: {os.strerror(e)}")
                self.maps.append((addr, length))
                log(f"locked {name}: {length / 2**30:.2f} GiB in {time.time() - t0:.0f} s")
        except BaseException:
            self.release()                               # what was locked before the failure
            raise
        finally:
            os.close(fd)

    def release(self):
        for addr, length in self.maps:
            libc.munlock(addr, length)
            libc.munmap(addr, length)
        if self.maps:
            log(f"unlocked {os.path.basename(self.path)}")
        self.maps = []


def engine_models():
    """The --model paths of every running `strata-poly --serve` (a lab test can run a second one)."""
    found = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                args = f.read().split(b"\0")
        except OSError:
            continue
        if args and args[0].endswith(b"strata-poly") and b"--serve" in args and b"--model" in args:
            i = args.index(b"--model")
            if i + 1 < len(args):
                found.append(args[i + 1].decode())
    return found


def engine_model(current=None):
    """The model to keep locked: the one locked now while an engine still runs it (two engines must not make it
    switch back and forth every interval), else the first engine's, else None."""
    models = engine_models()
    if current in models:
        return current
    return models[0] if models else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model", nargs="?", help="a GGUF to lock now (else --follow-engine)")
    ap.add_argument("--tensor", action="append", default=None,
                    help="substring of the tensor names to lock (repeatable; default per_layer_token_embd)")
    ap.add_argument("--follow-engine", action="store_true")
    ap.add_argument("--interval", type=float, default=30)
    ap.add_argument("--keep-free-gib", type=float, default=8)
    ap.add_argument("--release-below-gib", type=float, default=4,
                    help="unlock at once when MemAvailable falls under this (a game starts); lock again only when the "
                         "lock would leave --keep-free-gib available")
    ap.add_argument("--list", action="store_true", help="print the tensors that would be locked and exit")
    a = ap.parse_args()
    pats = a.tensor or ["per_layer_token_embd"]
    keep = int(a.keep_free_gib * 2**30)
    if a.list:
        path = a.model or engine_model()
        sel = [t for t in tensors(path) if any(p in t[0] for p in pats)]
        for name, start, size in sel:
            print(f"{name}\t{start}\t{size / 2**30:.2f} GiB")
        print(f"total {sum(s for *_, s in sel) / 2**30:.2f} GiB of {path}")
        return 0
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    pin, warned = None, None
    release_below = int(a.release_below_gib * 2**30)
    keep = max(keep, release_below + 2 * 2**30)   # a lock must leave more than the release mark, or it flaps
    while not stop:
        if pin and mem_available() < release_below:
            # locked pages cannot be reclaimed; under pressure they made the kernel kill the engine itself (an order-3
            # allocation failed with swap free). Give them back; the next lock waits for --keep-free-gib.
            log(f"MemAvailable under {a.release_below_gib:g} GiB: unlocking to give the memory back")
            pin.release()
            pin, warned = None, None
        want = a.model or (engine_model(pin.path if pin else None) if a.follow_engine else None)
        if want and not os.path.isabs(want):
            want = None
        if pin and pin.path != want:
            pin.release()
            pin = None
        if want and pin is None:
            try:
                pin = Pin(want, pats, keep)
                warned = None
            except (OSError, ValueError, MemoryError) as e:
                if warned != str(e):
                    log(f"not locked yet: {e}")
                    warned = str(e)
        if not a.follow_engine and pin is None and not a.model:
            break
        for i in range(int(a.interval * 10)):
            if stop or (pin and i % 10 == 0 and mem_available() < release_below):
                break           # pressure is checked every second, not every interval
            time.sleep(0.1)
    if pin:
        pin.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
