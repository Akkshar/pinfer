"""M7 window 1: read the log of pi/m7-window1.sh and tabulate what it decides.

    uv run python analysis/m7_window1.py LOG [--out FILE.md]

Sections: the `pinfer gemm` sweep (GOP/s and % of the SDOT peak per shape,
type, T and blocking; the blocking that minimises the 1.7B layer's GEMM
time), thread scaling and grids, the GEMV layout x backing 2x2, the decode
backing A/B, the pp512 smoke, the prefill per-op profile and the llama.cpp
probe. A block is read with the `state temp_mC=.. throttled=..` lines around
it; one at 75 C or above, or with a throttle bit set now or newly set, is
marked invalid and left out of every choice (METHOD.md).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from m6_window_a import STATE, valid  # noqa: E402

HEAD = [
    ("gemm", re.compile(r"^gemm ty=(\w+) shape=(\d+x\d+) T=(\d+) (.+)$")),
    ("gemv", re.compile(r"^gemv layout=(\w+) mem=(\w+) T=(\d+)")),
    ("backing", re.compile(r"^flags: T=(\d+) backing=(\w+)")),
    ("pp", re.compile(r"^flags: q=(\w+) T=(\d+) (.+)$")),
    ("llama", re.compile(r"^llama build=(\w+) q=(\w+) T=(\d+) variant=(\w+)")),
]
# Products of one Qwen3-1.7B layer by shape (rows x cols): q, o; k, v; gate, up; down.
LAYER_SHAPES = {"2048x2048": 2, "1024x2048": 2, "6144x2048": 2, "2048x6144": 1}
RSS = re.compile(r"Maximum resident set size \(kbytes\): (\d+)")


def parse(text: str) -> list[dict]:
    """Blocks: {section, kind, key, json: [records], other: [lines], pre, post}."""
    blocks: list[dict] = []
    section, last, cur = "", None, None
    for line in text.splitlines():
        if line.startswith("== "):
            section = line[3:].strip()
            continue
        m = STATE.match(line)
        if m:
            st = (int(m.group(1)), int(m.group(2), 16))
            if cur is not None and cur["pre"] is not None and cur["post"] is None and (cur["json"] or cur["other"]):
                cur["post"] = st
            last = st
            continue
        for kind, rx in HEAD:
            m = rx.match(line)
            if m:
                cur = {"section": section, "kind": kind, "key": m.groups(), "json": [], "other": [], "pre": last, "post": None}
                blocks.append(cur)
                break
        else:
            if cur is None:
                continue
            if line.startswith("{"):
                try:
                    cur["json"].append(json.loads(line))
                except json.JSONDecodeError:
                    cur["other"].append(line)
            elif line.strip():
                cur["other"].append(line.strip())
    return blocks


def med(xs) -> float:
    return float(np.median(xs)) if len(xs) else float("nan")


def gemm_cells(blocks: list[dict]) -> dict:
    """(ty, shape, T, blocking, grid) -> {gop, pct, ok}; later blocks of the same key replace earlier ones."""
    cells = {}
    for b in blocks:
        if b["kind"] != "gemm":
            continue
        ty, shape, t = b["key"][0], b["key"][1], int(b["key"][2])
        for r in b["json"]:
            if r.get("tool") != "pinfer gemm":
                continue
            key = (ty, shape, int(r["n_threads"]), r["blocking"], r.get("grid"))
            g = med(r["samples_gop_s"])
            cells[key] = {"gop": g, "pct": 100.0 * g / (r["peak_gop_s_per_core"] * r["n_threads"]), "ok": valid(b), "t_block": t}
    return cells


def gemm_tables(cells: dict) -> tuple[list[str], dict]:
    out = ["## GEMM sweep (`pinfer gemm`, 512 tokens), median GOP/s and % of the SDOT peak", ""]
    groups = defaultdict(list)
    for (ty, shape, t, blk, grid), c in cells.items():
        if grid is None:
            groups[(ty, shape, t)].append((blk, c))
    for (ty, shape, t) in sorted(groups):
        rows = sorted(groups[(ty, shape, t)], key=lambda x: -x[1]["gop"])
        best = rows[0]
        out.append(f"- {ty} {shape} T={t}: best {best[0]} {best[1]['gop']:.1f} GOP/s ({best[1]['pct']:.1f} %); "
                   + ", ".join(f"{b} {c['gop']:.1f}{'' if c['ok'] else ' (INVALID)'}" for b, c in rows[1:8]))
    # The blocking with the least GEMM time for one layer, among those measured on every layer shape.
    choice = {}
    out += ["", "## Blocking for the 1.7B layer (time of the layer's GEMM products, valid cells only)", "",
            "| type | T | blocking | layer GEMM ms (512 tokens) | vs best |", "|---|---|---|---|---|"]
    for ty in sorted({k[0] for k in cells}):
        for t in sorted({k[2] for k in cells if k[0] == ty}):
            times = {}
            for blk in sorted({k[3] for k in cells if k[0] == ty and k[2] == t and k[4] is None}):
                ms = 0.0
                for shape, n in LAYER_SHAPES.items():
                    c = cells.get((ty, shape, t, blk, None))
                    if c is None or not c["ok"]:
                        ms = None
                        break
                    r, k = map(int, shape.split("x"))
                    ms += n * 2 * r * k * 512 / (c["gop"] * 1e9) * 1e3
                if ms is not None:
                    times[blk] = ms
            if not times:
                continue
            best = min(times.values())
            for blk, ms in sorted(times.items(), key=lambda x: x[1])[:6]:
                out.append(f"| {ty} | {t} | {blk} | {ms:.2f} | {ms / best:.3f} |")
            choice[(ty, t)] = min(times, key=times.get)
    return out, choice


def scaling_table(cells: dict) -> list[str]:
    out = ["", "## GEMM thread scaling (default blocking) and grids at T=4, GOP/s (% peak)", "",
           "| type | shape | T=1 | T=2 | T=3 | T=4 | 2x2 | 1x4 |", "|---|---|---|---|---|---|---|---|"]
    keys = sorted({(k[0], k[1], k[3]) for k in cells if k[3] == "2,1,64,64"})
    for ty, shape, blk in keys:
        f = lambda c: "–" if c is None else f"{c['gop']:.1f} ({c['pct']:.0f} %){'' if c['ok'] else ' INV'}"
        row = [f(cells.get((ty, shape, t, blk, None))) for t in (1, 2, 3, 4)]
        row += [f(cells.get((ty, shape, 4, blk, g))) for g in ("2x2", "1x4")]
        out.append(f"| {ty} | {shape} | " + " | ".join(row) + " |")
    return out


def simple_table(blocks: list[dict], kind: str, title: str, key_names: list[str], field: str) -> list[str]:
    """Median of every sample of `field` over the valid blocks of the same key."""
    acc, bad = defaultdict(list), defaultdict(int)
    for b in blocks:
        if b["kind"] != kind:
            continue
        for r in b["json"]:
            if field not in r or r.get("tool") == "pinfer prof":
                continue
            if valid(b):
                acc[b["key"]].extend(r[field])
            else:
                bad[b["key"]] += 1
    out = ["", f"## {title}", "", "| " + " | ".join(key_names) + " | median | samples | invalid blocks |",
           "|" + "---|" * (len(key_names) + 3)]
    for k in sorted(set(acc) | set(bad)):
        out.append("| " + " | ".join(k) + f" | {med(acc[k]):.3f} | {len(acc[k])} | {bad[k]} |")
    return out


def prof_section(blocks: list[dict]) -> list[str]:
    out = ["", "## Prefill per-op profile (pp512, prof build), share of the call's wall time", ""]
    for b in blocks:
        if b["kind"] != "pp" or "prof" not in b["key"][2]:
            continue
        for r in b["json"]:
            if r.get("tool") != "pinfer prof":
                continue
            wall = max(r["wall_ticks"], 1)
            ops = sorted(r["ops"], key=lambda o: -o["ticks"])
            hz = r["hz"]
            parts = []
            for o in ops[:8]:
                s = o["ticks"] / hz
                gops = o["ops"] / s / 1e9 if o["ops"] else 0.0
                parts.append(f"{o['name']} {100 * o['ticks'] / wall:.1f} %" + (f" ({gops:.1f} GOP/s)" if gops else ""))
            out.append(f"- q={b['key'][0]} T={b['key'][1]}: coverage {100 * r['coverage']:.1f} %; " + "; ".join(parts))
    return out


def llama_rss(blocks: list[dict]) -> list[str]:
    out = []
    for b in blocks:
        if b["kind"] == "llama":
            for line in b["other"]:
                m = RSS.search(line)
                if m:
                    out.append(f"- {' '.join(b['key'])}: peak RSS {int(m.group(1)) / 1024:.0f} MB")
    return (["", "## llama.cpp peak RSS", ""] + out) if out else []


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("log", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    blocks = parse(a.log.read_text(encoding="utf-8", errors="replace"))
    cells = gemm_cells(blocks)
    md, choice = gemm_tables(cells)
    md += scaling_table(cells)
    md += simple_table(blocks, "gemv", "GEMV 151936 x 2048 Q8_0, layout x backing, GB/s", ["layout", "mem", "T"], "samples_gb_s")
    md += simple_table(blocks, "backing", "Decode 1.7B Q8_0 tg64, backing A/B, tok/s", ["T", "backing"], "samples_ts")
    md += simple_table(blocks, "pp", "pp512 smoke, 1.7B, tok/s", ["q", "T", "variant"], "samples_ts")
    md += prof_section(blocks)
    md += simple_table(blocks, "llama", "llama.cpp pp512 probe, tok/s", ["build", "q", "T", "variant"], "samples_ts")
    md += llama_rss(blocks)
    md += ["", "## Chosen blocking per type and T (least layer GEMM time)", ""]
    md += [f"- {ty} T={t}: {blk}" for (ty, t), blk in sorted(choice.items())]
    text = "\n".join(md) + "\n"
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
