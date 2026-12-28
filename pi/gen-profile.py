#!/usr/bin/env python3
"""Where does another program's time go while it generates? (needs only python3 and nm; no root, nothing installed)

    pi/gen-profile.py OUT.json -- llama-bench ... --progress

Starts the program, waits for the line "generation run" on its stderr (llama-bench --progress prints it when the
prompt has been read), then samples which function each of its threads is in, until it ends. Samples count CPU time in
user space, so a thread that spins at a barrier shows up as that barrier, and one that sleeps doesn't show up at all.

For one question (docs/writeup-1.md §9): which functions take the extra time after a long prompt. A diagnosis with
one run per case, not a benchmark; the sampling itself costs time.
"""

import bisect
import ctypes
import json
import mmap
import os
import platform
import re
import signal
import struct
import subprocess
import sys
import threading
import time
from collections import Counter

HZ = 499
PAGES = max(1, 65536 // mmap.PAGESIZE)  # 64 KiB per thread, about 4 s of 32-byte samples; the kernel allows about 0.5 MB in all
START = re.compile(r"(?<!warmup )generation run")
SYS_PERF_EVENT_OPEN = {"x86_64": 298, "aarch64": 241}
SOFTWARE, CPU_CLOCK = 1, 0
IP, TID, TIME = 1, 2, 4
DISABLED, EXCLUDE_KERNEL, EXCLUDE_HV, FREQ = 1 << 0, 1 << 5, 1 << 6, 1 << 10
ENABLE = 0x2400
SAMPLE, LOST = 9, 2


def records(buf, head: int, tail: int, size: int):
    """(type, body) of every record between tail and head in a ring of `size` bytes."""
    while tail < head:
        kind, _, n = struct.unpack("<IHH", bytes(buf[(tail + i) % size] for i in range(8)))
        if n < 8:
            raise ValueError(f"a record of {n} bytes")
        yield kind, bytes(buf[(tail + i) % size] for i in range(8, n))
        tail += n


class Thread:
    """The samples of one thread."""

    def __init__(self, libc, tid: int):
        attr = struct.pack("<IIQQQQQIIQ", SOFTWARE, 64, CPU_CLOCK, HZ, IP | TID | TIME, 0,
                           DISABLED | EXCLUDE_KERNEL | EXCLUDE_HV | FREQ, 1, 0, 0)
        self.fd = libc.syscall(SYS_PERF_EVENT_OPEN[platform.machine()], attr, tid, -1, -1, 8)
        if self.fd < 0:
            raise OSError(ctypes.get_errno(), f"perf_event_open for thread {tid}")
        page = mmap.PAGESIZE
        self.size, self.map = PAGES * page, mmap.mmap(self.fd, (1 + PAGES) * page)
        self.data = memoryview(self.map)[page:]
        self.ips, self.lost, self.tid = [], 0, tid
        if libc.ioctl(self.fd, ENABLE, 0) < 0:
            raise OSError(ctypes.get_errno(), "perf ioctl")

    def drain(self) -> None:
        head, tail = struct.unpack_from("<QQ", self.map, 1024)
        for kind, body in records(self.data, head, tail, self.size):
            if kind == SAMPLE:
                self.ips.append(struct.unpack_from("<Q", body)[0])
            elif kind == LOST:
                self.lost += struct.unpack_from("<QQ", body)[1]
        struct.pack_into("<Q", self.map, 1032, head)


class Symbols:
    """Address -> function, from /proc/<pid>/maps and nm."""

    def __init__(self, maps: str, nm=None):
        self.areas, self.tables, self.nm = [], {}, nm or self.run_nm
        for line in maps.splitlines():
            f = line.split(None, 5)
            if len(f) == 6 and "x" in f[1] and f[5].startswith("/"):
                a, b = (int(x, 16) for x in f[0].split("-"))
                self.areas.append((a, b, int(f[2], 16), f[5]))

    @staticmethod
    def run_nm(path: str) -> str:
        """Defined symbols; those of a stripped library from its dynamic table."""
        for extra in ([], ["-D"]):
            out = subprocess.run(["nm", "-C", "--defined-only", *extra, path], capture_output=True, text=True).stdout
            if out:
                return out
        return ""

    def table(self, path: str):
        if path not in self.tables:
            rows = sorted((int(f[0], 16), f[2]) for f in (x.split(None, 2) for x in self.nm(path).splitlines()) if len(f) == 3 and f[1] in "tTwWiu")
            self.tables[path] = [r[0] for r in rows], [r[1] for r in rows], self.segments(path)
        return self.tables[path]

    @staticmethod
    def segments(path: str) -> list[tuple[int, int, int]]:
        """(file offset, address, size) of the ELF's load segments: a symbol's address isn't its place in the file."""
        try:
            with open(path, "rb") as fh:
                head = fh.read(64)
                off, (size, n) = struct.unpack_from("<Q", head, 32)[0], struct.unpack_from("<HH", head, 54)
                fh.seek(off)
                raw = fh.read(size * n)
        except OSError:
            return []
        rows = [struct.unpack_from("<IIQQQQ", raw, i * size) for i in range(n)]
        return [(r[2], r[3], r[5]) for r in rows if r[0] == 1]

    def name(self, ip: int) -> str:
        for a, b, offset, path in self.areas:
            if a <= ip < b:
                starts, names, segs = self.table(path)
                at = ip - a + offset
                at = next((at - o + v for o, v, n in segs if o <= at < o + n), at)
                i = bisect.bisect_right(starts, at) - 1
                return names[i] if i >= 0 else f"? in {os.path.basename(path)}"
        return "? outside every file"


def main() -> int:
    if len(sys.argv) < 4 or sys.argv[2] != "--":
        print(__doc__, file=sys.stderr)
        return 2
    out, cmd = sys.argv[1], sys.argv[3:]
    libc = ctypes.CDLL(None, use_errno=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        return sample(libc, p, out, cmd)
    finally:  # an error here or a SIGTERM must not leave the program running
        if p.poll() is None:
            p.kill()
            p.wait()


def sample(libc, p: subprocess.Popen, out: str, cmd: list[str]) -> int:
    stdout: list[str] = []
    reader = threading.Thread(target=lambda: stdout.append(p.stdout.read()))
    reader.start()
    for line in p.stderr:
        print(line, end="", file=sys.stderr)
        if START.search(line):
            break
    else:
        p.wait()
        print("no line 'generation run' on stderr: was --progress given?", file=sys.stderr)
        return 1
    rest = threading.Thread(target=lambda: sys.stderr.write(p.stderr.read()))
    rest.start()
    seen: dict[int, Thread] = {}
    maps, began = "", time.monotonic()
    while p.poll() is None:
        try:
            for tid in map(int, os.listdir(f"/proc/{p.pid}/task")):
                if tid not in seen:
                    seen[tid] = Thread(libc, tid)
            with open(f"/proc/{p.pid}/maps") as f:
                maps = f.read() or maps
        except (FileNotFoundError, ProcessLookupError):
            pass
        for t in seen.values():
            t.drain()
        time.sleep(0.2)
    seconds = time.monotonic() - began
    for t in seen.values():
        t.drain()
    reader.join()
    rest.join()
    sym = Symbols(maps)
    where = {ip: sym.name(ip) for t in seen.values() for ip in set(t.ips)}
    by = Counter(where[ip] for t in seen.values() for ip in t.ips)
    total, lost = sum(by.values()), sum(t.lost for t in seen.values())
    result = {"cmd": cmd, "exit_code": p.returncode, "sampled_s": round(seconds, 2), "hz": HZ, "samples": total, "lost": lost,
              "threads": {t.tid: len(t.ips) for t in seen.values()}, "functions": dict(by.most_common()), "stdout": stdout[0]}
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(f"{total} samples of {len(seen)} threads in {seconds:.1f} s, {lost} lost")
    for name, n in by.most_common(14):
        print(f"{100 * n / max(total, 1):6.2f} %  {name[:110]}")
    return p.returncode


if __name__ == "__main__":
    sys.exit(main())
