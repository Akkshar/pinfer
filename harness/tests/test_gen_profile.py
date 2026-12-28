"""pi/gen-profile.py: the ring buffer and the way from an address to a function. The sampling itself needs Linux."""

import importlib.util
import struct
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("gen_profile", Path(__file__).parents[2] / "pi" / "gen-profile.py")
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)


def record(kind: int, body: bytes) -> bytes:
    return struct.pack("<IHH", kind, 0, 8 + len(body)) + body


def test_records_are_read_across_the_end_of_the_ring():
    rows = [record(G.SAMPLE, struct.pack("<QIIQ", ip, 1, 2, 3)) for ip in (10, 20, 30)]
    ring, tail = bytearray(100), 100 - 40  # the second record crosses the end
    for i, b in enumerate(b"".join(rows)):
        ring[(tail + i) % 100] = b
    got = [struct.unpack_from("<Q", body)[0] for kind, body in G.records(memoryview(ring), tail + 96, tail, 100) if kind == G.SAMPLE]
    assert got == [10, 20, 30]


def test_a_broken_record_is_not_an_endless_loop():
    with pytest.raises(ValueError):
        list(G.records(memoryview(bytearray(64)), 32, 0, 64))


def test_an_address_becomes_the_function_that_holds_it():
    maps = """00400000-00410000 r--p 00000000 08:02 1 /opt/bench
00410000-00420000 r-xp 00010000 08:02 1 /opt/bench
7f000000-7f010000 r-xp 00002000 08:02 2 /opt/lib with space.so
7ffd0000-7ffd1000 r-xp 00000000 00:00 0 [vdso]"""
    tables = {"/opt/bench": "0000000000010000 T main\n0000000000010100 t weights(float*, int)\n0000000000030000 B data",
              "/opt/lib with space.so": "0000000000002000 T attention"}
    s = G.Symbols(maps, nm=tables.__getitem__)
    assert [s.name(x) for x in (0x410000, 0x4100FF, 0x410100, 0x7F000010)] == ["main", "main", "weights(float*, int)", "attention"]
    assert s.name(0x7FFD0010) == s.name(0x5) == "? outside every file"


def test_the_warm_up_does_not_start_the_sampling():
    assert G.START.search("llama-bench: benchmark 1/1: generation run 1/1")
    assert not G.START.search("llama-bench: benchmark 1/1: warmup generation run")
    assert not G.START.search("llama-bench: benchmark 1/1: depth run 1/1")
