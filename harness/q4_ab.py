"""Reads the log of pi/q4-ab.sh and applies its decision rule.

    python q4_ab.py ../data/raw/ab-q4/q4-ab.log [other logs of the same binaries]

Speeds come from the first log only; dumps are collected from all of them. A
change stays only if every dump of its own binary is byte-identical and pp512 at T=4 gains at
least 2 % for Qwen3-1.7B Q4_0. The gain is the geometric mean over the rounds
of new / old, both measured in the same round, with a 95 % t interval. Runs
that reached 75 C, set a throttle bit, or were killed don't count.
"""

from __future__ import annotations

import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

GAIN = 1.02
# Two-sided 95 % t quantiles by degrees of freedom.
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def parse(text: str) -> tuple[list[dict], dict]:
    """(counted and uncounted runs with their JSON records, facts about the log)."""
    runs: list[dict] = []
    facts = {"same": [], "different": [], "problems": [], "done": False}
    for line in text.splitlines():
        if line.startswith("RUN "):
            r = dict(re.findall(r"(\S+?)=(\S+)", line))
            r["records"] = []
            r["counts"] = int(r["peak_mC"]) < 75000 and r["throttled"] == "0x0" and r["killed"] == "0"
            runs.append(r)
        elif line.startswith("{") and runs:
            runs[-1]["records"].append(json.loads(line))
        elif line.startswith(("SAME ", "DIFFERENT ")):
            # Before the script named the binary, it dumped only `new`.
            b = re.search(r"bin=(\S+)", line)
            facts["same" if line.startswith("SAME ") else "different"].append((b[1] if b else "new", line))
        elif line.startswith(("FAILED", "SKIPPED", "THROTTLE", "warning")):
            facts["problems"].append(line)
        elif line.startswith("ALL DONE"):
            facts["done"] = True
    return runs, facts


def ratio(new: dict[str, float], old: dict[str, float]) -> tuple[float, float, float, int] | None:
    """Geometric mean and 95 % interval of new / old over the rounds both have."""
    logs = [math.log(new[r] / old[r]) for r in sorted(new.keys() & old.keys())]
    if not logs:
        return None
    m = statistics.fmean(logs)
    if len(logs) == 1:
        return math.exp(m), 0.0, math.inf, 1
    h = T95[len(logs) - 1] * statistics.stdev(logs) / math.sqrt(len(logs))
    return math.exp(m), math.exp(m - h), math.exp(m + h), len(logs)


def table(runs: list[dict], stage: str, key, value) -> dict:
    """{cell: {variant: {round: value}}} of the runs of `stage` that count."""
    out: dict = defaultdict(lambda: defaultdict(dict))
    for r in runs:
        if r["stage"] == stage and r["counts"]:
            for rec in r["records"]:
                cell, variant = key(r, rec)
                out[cell][variant][r["round"]] = value(rec)
    return out


def main(argv: list[str]) -> int:
    runs, facts = parse(Path(argv[1]).read_text(encoding="utf-8"))
    print(f"{len(runs)} runs, {sum(not r['counts'] for r in runs)} don't count; finished: {facts['done']}")
    for extra in argv[2:]:
        _, more = parse(Path(extra).read_text(encoding="utf-8"))
        for k in ("same", "different", "problems"):
            facts[k] += more[k]
    for p in facts["problems"]:
        print("  ", p)

    print("\nInstructions (one core): instructions per cycle, 2.0 = both vector pipes")
    for r in runs:
        if r["stage"] == "cost":
            for rec in r["records"]:
                per = rec["ops_per_cycle_per_core"]
                print(f"  {rec['kernel']:<10} {per / 32 if rec['kernel'] == 'sdot' else per:.2f}")

    print("\nMatrix products, % of the SDOT peak (512 tokens)")
    g = table(
        runs,
        "gemm",
        lambda r, rec: (
            (rec["ty"], rec["n_threads"], f"{rec['rows']}x{rec['cols']}"),
            (r["bin"], rec["blocking"]),
        ),
        lambda rec: rec["pct_peak"],
    )
    names = sorted({v for c in g.values() for v in c}, key=lambda v: (["old", "add", "new"].index(v[0]), v[1]))
    print("  " + " | ".join(["cell".ljust(24), *(f"{b} {k}" for b, k in names)]))
    for cell in sorted(g):
        vals = [g[cell].get(n) for n in names]
        print("  " + " | ".join([" ".join(map(str, cell)).ljust(24), *(f"{statistics.fmean(v.values()):.1f}" if v else "-" for v in vals)]))

    print("\npp512, T=4, tokens/s and ratio to old in the same round")
    p = table(runs, "pp", lambda r, rec: (r["model"], r["bin"]), lambda rec: rec["avg_ts"])
    ok = {}
    for model, by in sorted(p.items()):
        for v in ("old", "new", "big"):
            if v not in by:
                continue
            q = ratio(by[v], by["old"])
            line = f"  {model:<10} {v:<4} {statistics.fmean(by[v].values()):7.2f} t/s"
            if v != "old" and q:
                line += f"  x{q[0]:.4f} [{q[1]:.4f}, {q[2]:.4f}] n={q[3]}"
                ok[model, v] = q
            print(line)

    print()
    verdicts = {}
    for v in ("new", "big"):
        good, bad = (sum(b == v for b, _ in facts[k]) for k in ("same", "different"))
        same = good > 0 and bad == 0
        print(f"Dumps of {v}: {good} identical, {bad} different")
        q = ok.get(("1.7b-q4_0", v))
        verdicts[v] = bool(same and q and q[0] >= GAIN and q[1] > 1.0)
        why = "no data" if not q else f"x{q[0]:.4f}, needs >= {GAIN} with the interval above 1"
        print(f"{v}: {'KEEP' if verdicts[v] else 'DO NOT KEEP'} ({why}; dumps {'identical' if same else 'NOT shown identical'})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
