"""m7_window1.py: the window-1 log parser, the thermal gate and the blocking choice."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import m7_window1 as w1  # noqa: E402


def state(temp=60000, thr="0x0"):
    return f"state temp_mC={temp} throttled={thr}"


def gemm(ty, t, blk, gop, grid=None):
    return json.dumps({"tool": "pinfer gemm", "ty": ty, "n_threads": t, "blocking": blk, "grid": grid,
                       "samples_gop_s": [gop, gop + 1, gop - 1], "peak_gop_s_per_core": 153.5})


def log(hot_blk=None):
    lines = ["== GEMM sweep (pinfer gemm, 512 tokens), pinned"]
    for shape in w1.LAYER_SHAPES:
        for blk, gop in (("2,1,64,64", 100.0), ("3,2,64,64", 120.0), ("2,2,32,16", 110.0)):
            hot = blk == hot_blk
            lines += [state(), f"gemm ty=q8_0 shape={shape} T=1 tiles", gemm("q8_0", 1, blk, gop), state(80000 if hot else 60000)]
    lines += ["== GEMM thread scaling and grids, default blocking", state(), "gemm ty=q8_0 shape=6144x2048 T=4 grid=2x2",
              gemm("q8_0", 4, "2,1,64,64", 300.0, "2x2"), state()]
    lines += ["== pp512 smoke", state(), "flags: q=q8_0 T=4 default",
              json.dumps({"tool": "pinfer bench", "samples_ts": [30.0, 31.0]}), state()]
    lines += ["== prefill per-op profile", state(), "flags: q=q8_0 T=1 prof",
              json.dumps({"tool": "pinfer bench", "samples_ts": [10.0]}),
              json.dumps({"tool": "pinfer prof", "hz": 1000, "wall_ticks": 1000, "coverage": 0.97,
                          "ops": [{"name": "proj_gate_up", "ticks": 500, "ops": 5e9}, {"name": "attn", "ticks": 200, "ops": 0}]}),
              state()]
    lines += ["== llama.cpp probe", state(), "llama build=default q=q8_0 T=4 variant=plain",
              json.dumps({"tool": "llama", "samples_ts": [42.0, 42.5]}), "\tMaximum resident set size (kbytes): 2097152", state()]
    return "\n".join(lines)


def test_parse_reads_every_block_kind():
    kinds = [b["kind"] for b in w1.parse(log())]
    assert kinds.count("gemm") == 13 and kinds.count("pp") == 2 and kinds.count("llama") == 1


def test_the_blocking_choice_takes_the_least_layer_time():
    _, choice = w1.gemm_tables(w1.gemm_cells(w1.parse(log())))
    assert choice == {("q8_0", 1): "3,2,64,64"}


def test_a_hot_block_is_left_out_of_the_choice():
    _, choice = w1.gemm_tables(w1.gemm_cells(w1.parse(log(hot_blk="3,2,64,64"))))
    assert choice == {("q8_0", 1): "2,2,32,16"}


def test_pct_of_peak_and_grid_cells():
    cells = w1.gemm_cells(w1.parse(log()))
    c = cells[("q8_0", "6144x2048", 4, "2,1,64,64", "2x2")]
    assert abs(c["pct"] - 100 * 300 / (153.5 * 4)) < 1e-9


def test_main_writes_the_report(tmp_path):
    p = tmp_path / "w1.log"
    p.write_text(log(), encoding="utf-8")
    out = tmp_path / "w1.md"
    assert w1.main([str(p), "--out", str(out)]) == 0
    md = out.read_text(encoding="utf-8")
    assert "proj_gate_up 50.0 % (10.0 GOP/s)" in md and "peak RSS 2048 MB" in md and "q8_0 T=1: 3,2,64,64" in md
    assert "| q8_0 | 4 | default | 30.500 | 2 | 0 |" in md
