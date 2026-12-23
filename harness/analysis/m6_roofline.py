"""M6 decode roofline: every op of the decode pass against the bandwidth and compute ceilings.

    uv run python analysis/m6_roofline.py PROF.jsonl [--raw ../data/raw/m6-decode] [--membw 1=13.85,2=13.17]
                                          [--peak-gops-core 153.5] [--out OUT.md]

PROF.jsonl holds the `pinfer bench --prof -o jsonl` lines (built with
`--features prof`; other lines are skipped). For each one the script
aggregates the ops over the layers and prints, per op: its share of the token
wall time, the time per token, the bytes and operations it moves per token,
the GB/s and GOP/s it reaches, and those as a percentage of the ceilings for
the run's thread count (membw read, and T times the per-core sdot peak).

`ops` follows prof.rs: 2 x rows x cols (one multiply and one add per weight)
for the matrix products, and a few per element for the norms, rope and silu;
`bytes` is the weight bytes streamed for a product and the bytes read and
written for the rest. The ceilings come from a campaign's `ceilings/*.jsonl`
(`--raw`) or the command line; without them the percentage columns are blank.

The profiler's coverage (the ops' share of the token wall time) must reach
95 % for the table to count; the script reports it and exits 1 below.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from baseline_table import ceilings_summary, load  # noqa: E402

COVERAGE_MIN = 0.95


def ceilings(raw: Path | None, membw_arg: str | None, peak_core: float | None):
    membw: dict[int, float] = {}
    peak = peak_core
    if raw is not None:
        _, _, ceil = load(raw)
        mb, pk = ceilings_summary(ceil)
        sizes = {k[2] for k in mb if k[0] == "read"}
        if sizes:
            big = max(sizes)
            membw = {k[1]: float(np.median(v)) for k, v in mb.items() if k[0] == "read" and k[2] == big}
        t1 = pk.get(("sdot", 1))
        if peak is None and t1:
            peak = float(np.median([r["gops_median"] for r in t1]))
    if membw_arg:
        for kv in membw_arg.split(","):
            t, v = kv.split("=")
            membw[int(t)] = float(v)
    return membw, peak


def is_product(op: str) -> bool:
    return op.startswith("proj_") or op == "head"


def report(rec: dict, membw: dict[int, float], peak_core: float | None) -> tuple[list[str], float]:
    hz = float(rec["hz"])
    tokens = int(rec["tokens"])
    wall = int(rec["wall_ticks"])
    t = int(rec["n_threads"])
    mb = membw.get(t)
    pk = peak_core * t if peak_core else None
    rows = sorted(rec["ops"], key=lambda o: -o["ticks"])
    cov = sum(o["ticks"] for o in rows) / wall
    tok_s = tokens / (wall / hz)
    L = [
        f"### {rec['test']}, T={t}, fuse `{rec['fuse']}`: {tokens} tokens, {1e3 * wall / hz / tokens:.2f} ms/token "
        f"({tok_s:.2f} tok/s with the timers on); coverage {100 * cov:.1f} %",
        "",
        "| op | % of token | µs/token | MB/token | GB/s | % membw | GOP/s | % peak | bound |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for o in rows:
        secs = o["ticks"] / hz
        per_tok_us = 1e6 * secs / tokens
        gb = o["bytes"] / secs / 1e9
        gop = o["ops"] / secs / 1e9
        pm = f"{100 * gb / mb:.0f}" if mb else "–"
        # The two ceilings are DRAM read bandwidth and the integer SDOT peak. Only the
        # products stream weights and run SDOT; the other ops work on f32 and f16
        # data, mostly in the caches, so they get no share of SDOT and no bound.
        product = is_product(o["name"])
        pp = f"{100 * gop / pk:.0f}" if pk and product else "–"
        # Bound by whichever ceiling the product is closer to, or by neither.
        bound = "–"
        if mb and pk and product:
            fm, fp = gb / mb, gop / pk
            bound = "memory" if fm >= fp and fm > 0.5 else "compute" if fp > 0.5 else "overhead"
        L.append(
            f"| {o['name']} | {100 * o['ticks'] / wall:.1f} | {per_tok_us:.0f} | {o['bytes'] / tokens / 1e6:.2f} "
            f"| {gb:.2f} | {pm} | {gop:.1f} | {pp} | {bound} |"
        )
    # The product ops together: the roofline of the weight stream itself.
    prod = [o for o in rows if is_product(o["name"])]
    if prod:
        ticks = sum(o["ticks"] for o in prod)
        gb = sum(o["bytes"] for o in prod) / (ticks / hz) / 1e9
        L += [
            "",
            f"Matrix products together: {100 * ticks / wall:.1f} % of the token, {gb:.2f} GB/s"
            + (f" = {100 * gb / mb:.0f} % of membw read at T={t} ({mb:.2f} GB/s)" if mb else "")
            + f"; everything else {100 * (1 - ticks / wall):.1f} %.",
        ]
    # Per-layer spread of the dominant product, to see a slow layer or node.
    big = max(rows, key=lambda o: o["ticks"])
    lt = np.asarray(big["layer_ticks"][:-1], dtype=float)
    if lt.size > 1 and lt.sum() > 0:
        L.append(
            f"Per-layer `{big['name']}` time: min {lt.min() / lt.mean():.2f}x, max {lt.max() / lt.mean():.2f}x of the mean."
        )
    L.append("")
    return L, cov


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("prof", type=Path)
    ap.add_argument("--raw", type=Path)
    ap.add_argument("--membw")
    ap.add_argument("--peak-gops-core", type=float)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    membw, peak = ceilings(a.raw, a.membw, a.peak_gops_core)
    recs = []
    for line in a.prof.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("tool") == "pinfer prof":
                recs.append(r)
    if not recs:
        raise SystemExit("no pinfer prof lines in " + str(a.prof))
    out = ["# M6 decode roofline", ""]
    if membw:
        out.append("membw read (GB/s): " + ", ".join(f"T={t}: {v:.2f}" for t, v in sorted(membw.items())))
    if peak:
        out.append(f"peak sdot: {peak:.1f} GOP/s per core")
    out.append("")
    worst = 1.0
    groups = defaultdict(list)
    for r in recs:
        groups[(r["test"], r["n_threads"], r["fuse"])].append(r)
    for key in sorted(groups):
        for r in groups[key]:
            lines, cov = report(r, membw, peak)
            out += lines
            worst = min(worst, cov)
    out.append(f"Lowest coverage: {100 * worst:.1f} % (needs >= {100 * COVERAGE_MIN:.0f} %).")
    out.append("")
    text = "\n".join(out)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text, encoding="utf-8", newline="\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    return 0 if worst >= COVERAGE_MIN else 1


if __name__ == "__main__":
    raise SystemExit(main())
