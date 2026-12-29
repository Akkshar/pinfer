"""Evaluates campaigns/explore-llama-newest.toml by the predictions in docs/llama-four-threads.md ("The newest version"), written before the runs.

    python analysis/llama_newest.py ../data/raw/explore-llama-newest
"""

import json
import statistics as st
import sys
from pathlib import Path

MODEL, VARIANTS, THREADS, N = "qwen3-1.7b-q8_0", ("unchanged", "4", "16"), (3, 4), 3


def read(raw: Path) -> dict:
    """(variant, threads) -> the valid runs: tok/s, and L3 refills in GB."""
    cells: dict = {(v, t): [] for v in VARIANTS for t in THREADS}
    for line in (raw / "runs.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("index") is None or not r["verdict"]["valid"]:
            continue
        variant = r["engine"].rsplit("-", 1)[1]
        said = [x for x in (raw / r["logs"]["stderr"]).read_text(encoding="utf-8").splitlines() if x.startswith("pieces per thread")]
        if r["model"] != MODEL or said != ([] if variant == "unchanged" else [f"pieces per thread: {variant}"]):
            raise ValueError(f"{r['run_id']}: not the variant it should be")
        cells[variant, r["threads"]].append({"ts": r["results"][0]["avg_ts"], "l3": r["measure"]["pmu"]["l3d_cache_refill"]["value"] * 64 / 1e9})
    if short := [k for k, v in cells.items() if len(v) != N]:
        raise ValueError(f"cells without {N} valid runs: {short}")
    return cells


def judge(cells: dict) -> dict[str, tuple[bool, str]]:
    def med(k, what="ts"):
        return st.median(x[what] for x in cells[k])

    ratio = med(("unchanged", 4)) / med(("unchanged", 3))
    same = [med(("4", t)) / med(("unchanged", t)) for t in THREADS]
    slowest, fastest = min(x["ts"] for x in cells["16", 4]), max(x["ts"] for x in cells["16", 3])
    l3 = med(("16", 4), "l3") / med(("4", 4), "l3")
    return {
        "1 the newest version still has it": (ratio <= 0.80, f"unchanged, four threads / three: {ratio:.3f} (at most 0.80)"),
        "2 the patch itself changes nothing": (all(abs(x - 1) <= 0.05 for x in same), f"4 pieces / unchanged: {same[0]:.3f} on three, {same[1]:.3f} on four (0.95 to 1.05)"),
        "3 smaller pieces remove it": (slowest > fastest, f"16 pieces: slowest on four {slowest:.1f}, fastest on three {fastest:.1f} tok/s"),
        "4 through the cache": (l3 <= 0.5, f"L3 refills on four threads, 16 pieces / 4: {l3:.2f} (at most 0.50)"),
    }


def main() -> None:
    cells = read(Path(sys.argv[1]))
    print("| Variant | Threads | tok/s (each run) | L3 refills (GB) |\n|" + "---|" * 4)
    for (v, t), runs in cells.items():
        each = ", ".join(f"{x['ts']:.1f}" for x in runs)
        print(f"| {v} | {t} | {st.median(x['ts'] for x in runs):.1f} ({each}) | {st.median(x['l3'] for x in runs):.0f} |")
    print()
    for name, (ok, why) in judge(cells).items():
        print(f"- {name}: {'holds' if ok else 'FAILS'}. {why}")


if __name__ == "__main__":
    main()
