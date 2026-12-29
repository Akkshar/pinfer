"""Evaluates campaigns/explore-llama-pieces.toml by the predictions in docs/llama-four-threads.md, written before the runs.

    python analysis/llama_pieces.py ../data/raw/explore-llama-pieces
"""

import json
import statistics as st
import sys
from pathlib import Path

Q8, Q4 = "qwen3-1.7b-q8_0", "qwen3-1.7b-q4_0"
PIECES, THREADS, N = (4, 8, 16), (3, 4), 3


def read(raw: Path) -> dict:
    """(model, pieces, threads) -> the valid runs: tok/s, instructions per cycle, L2 and L3 refills in GB."""
    cells: dict = {(m, p, t): [] for m in (Q8, Q4) for p in PIECES for t in THREADS}
    for line in (raw / "runs.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("index") is None or not r["verdict"]["valid"]:
            continue
        pieces = int(r["engine"].rsplit("-", 1)[1])
        if f"pieces per thread: {pieces}" not in (raw / r["logs"]["stderr"]).read_text(encoding="utf-8").splitlines():
            raise ValueError(f"{r['run_id']}: the setting did not reach llama.cpp")
        c = {k: v["value"] for k, v in r["measure"]["pmu"].items() if isinstance(v, dict)}
        cells[r["model"], pieces, r["threads"]].append({
            "ts": r["results"][0]["avg_ts"], "ipc": c["inst_retired"] / c["cpu_cycles"],
            "l2": c["l2d_cache_refill"] * 64 / 1e9, "l3": c["l3d_cache_refill"] * 64 / 1e9})
    short = [k for k, v in cells.items() if len(v) != N]
    if short:
        raise ValueError(f"cells without {N} valid runs: {short}")
    return cells


def judge(cells: dict) -> tuple[dict[str, tuple[bool, str]], str]:
    def ts(*k):
        return [x["ts"] for x in cells[k]]

    def med(k, what):
        return st.median(x[what] for x in cells[k])

    ratio = med((Q8, 4, 4), "ts") / med((Q8, 4, 3), "ts")
    slowest, fastest = min(ts(Q8, 16, 4)), max(ts(Q8, 16, 3))
    l3 = med((Q8, 16, 4), "l3") / med((Q8, 4, 4), "l3")
    control = med((Q4, 16, 4), "ts") / med((Q4, 4, 4), "ts")
    p = {
        "1 it repeats": (ratio <= 0.80, f"4 pieces, four threads / three: {ratio:.3f} (at most 0.80)"),
        "2 smaller pieces remove it": (slowest > fastest, f"16 pieces: slowest on four {slowest:.1f}, fastest on three {fastest:.1f} tok/s"),
        "3 through the cache": (l3 <= 0.5, f"L3 refills on four threads, 16 pieces / 4: {l3:.2f} (at most 0.50)"),
        "4 the control stays": (abs(control - 1) <= 0.05, f"Q4_0 on four threads, 16 pieces / 4: {control:.3f} (0.95 to 1.05)"),
    }
    ok = [v[0] for v in p.values()]
    if not ok[0]:
        said = "no conclusion: the slowdown did not repeat"
    elif not ok[1]:
        said = "the explanation is wrong: smaller pieces don't remove the slowdown"
    elif all(ok):
        said = "the explanation is supported"
    else:
        said = "smaller pieces remove the slowdown, but not every prediction holds"
    return p, said


def facts(raw: Path) -> dict[str, float]:
    """For claims.toml: pieces_tok_s/<model>/<pieces>/T<threads>. The texts call the piece size the cause, so nothing else may come out."""
    cells = read(raw)
    if (said := judge(cells)[1]) != "the explanation is supported":
        raise ValueError(f"{raw}: {said}")
    return {f"pieces_tok_s/{m}/{p}/T{t}": st.median(x["ts"] for x in v) for (m, p, t), v in cells.items()}


def main() -> None:
    cells = read(Path(sys.argv[1]))
    print("| Model | Pieces | Threads | tok/s (each run) | Instructions per cycle | L2 refills (GB) | L3 refills (GB) |\n|" + "---|" * 7)
    for (m, p, t), v in cells.items():
        def med(k, v=v):
            return st.median(x[k] for x in v)

        each = ", ".join(f"{x['ts']:.1f}" for x in v)
        print(f"| {m} | {p} | {t} | {med('ts'):.1f} ({each}) | {med('ipc'):.2f} | {med('l2'):.0f} | {med('l3'):.0f} |")
    p, said = judge(cells)
    print()
    for name, (ok, why) in p.items():
        print(f"- {name}: {'holds' if ok else 'FAILS'}. {why}")
    print(f"\n{said}")


if __name__ == "__main__":
    main()
