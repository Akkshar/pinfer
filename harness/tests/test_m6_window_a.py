"""m6_window_a.py: the Window A log parser, the thermal gate and the fusion pre-screen table."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import m6_window_a as wa  # noqa: E402


def gemv(ty, t, s):
    return json.dumps({"tool": "pinfer gemv", "ty": ty, "n_threads": t, "samples_gb_s": s})


def bench(f, ts):
    return json.dumps({"tool": "pinfer bench", "fuse": f, "samples_ts": ts})


def state(temp=60000, thr="0x0"):
    return f"state temp_mC={temp} throttled={thr}"


def log(hot=False):
    lines = ["Linux", "== GEMV throughput (151936 x 2048, the 1.7B output head), pinned"]
    for ty, g in (("q4_0", 11.0), ("q8_0", 12.0)):
        lines += [state(), f"ty={ty} T=1", gemv(ty.upper(), 1, [g, g + 0.1, g - 0.1]), state()]
    lines += ["== Q4_0 prefetch distance (PINFER_Q4_AHEAD bytes), GEMV 151936 x 2048", "ahead=0 T=1", gemv("Q4_0", 1, [9.0]), "ahead=512 T=1", gemv("Q4_0", 1, [11.0])]
    lines += ["== decode smoke, 1.7B Q4_0 tg64 -r 3: fuse none and all, T=1..4"]
    for f, v in (("none", 10.0), ("all", 11.0)):
        lines += [state(), f"flags: T=1 fuse={f}", bench(f, [v, v + 0.05, v - 0.05]), state()]
    lines += ["== per-op profile, 1.7B Q4_0 tg64 (prof build; timers on)", state(), "flags: T=1 fuse=all", bench("all", [10.5]),
              json.dumps({"tool": "pinfer prof", "coverage": 0.99, "wall_ticks": 100, "ops": [{"name": "gate_up", "ticks": 40}, {"name": "head", "ticks": 20}]}), state()]
    lines += ["== fusion pre-screen, 1.7B Q4_0 tg64 -r 5 greedy, T=2, ABBA order"]
    seq = ["none", "gate_up", "head", "gate_up", "none"]
    speed = {"none": 10.0, "gate_up": 10.6, "head": 10.0}
    for i, f in enumerate(seq):
        t = 76000 if (hot and i == 1) else 60000
        lines += [state(), f"flags: T=2 fuse={f}", bench(f, [speed[f] + 0.01 * k for k in range(5)]), state(t)]
    lines.append("== done")
    return "\n".join(lines)


def test_the_blocks_are_read_with_their_state_lines():
    blocks = wa.parse(log())
    assert [b["kind"] for b in blocks].count("flags") == 2 + 1 + 5
    pre = next(b for b in blocks if b["kind"] == "flags" and b["key"] == ("2", "none"))
    assert pre["pre"] == (60000, 0) and pre["post"] == (60000, 0)


def test_a_hot_or_throttled_block_is_not_valid():
    hot = [b for b in wa.parse(log(hot=True)) if b["kind"] == "flags" and b["section"].startswith("fusion")]
    assert [wa.valid(b) for b in hot] == [True, False, True, True, True]
    b = {"pre": (60000, 0), "post": (61000, 0x50000), "json": [1]}
    assert not wa.valid(b)  # a history bit newly set
    assert wa.valid({"pre": (60000, 0x50000), "post": (61000, 0x50000), "json": [1]})  # already set before: not new
    assert not wa.valid({"pre": (60000, 0), "post": (61000, 0x1), "json": [1]})  # throttled now


def test_the_tables(tmp_path, capsys):
    p = tmp_path / "log.txt"
    p.write_text(log())
    out_md = tmp_path / "o" / "a.md"
    assert wa.main([str(p), "--out", str(out_md)]) == 0
    text = capsys.readouterr().out
    assert "| q4_0 | 1 | 11.00 |" in text and "| q8_0 | 1 | 12.00 |" in text
    assert "| 1 | 9.00 | 11.00 |" in text  # ahead sweep (0 and 512 columns)
    assert "| 1 | 10.000 | 11.000 | 1.100 |" in text
    assert "99.0%" in text and "gate_up 40%" in text
    assert "gate_up" in text and "gate_up faster" in text  # +6 % over fuse none, CI above 1
    assert out_md.exists()


def test_a_profile_below_95_percent_fails(tmp_path):
    p = tmp_path / "log.txt"
    p.write_text(log().replace('"coverage": 0.99', '"coverage": 0.90'))
    assert wa.main([str(p)]) == 1
