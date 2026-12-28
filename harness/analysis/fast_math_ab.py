"""Judge the Pi speed test of the two fast-math changes by the rule in docs/fast-math.md.

usage: fast_math_ab.py ab.log [more-rounds.log]

Reads pi/prefill-ab.sh's log (stages fpp and ftg) and prints Markdown tables: the
median of the paired per-round ratios, its range, and the verdict on each change.
"""

import json
import re
import statistics as st
import sys

MODELS = ("1.7b-q8_0", "1.7b-q4_0", "0.6b-q8_0", "0.6b-q4_0")
CELLS = [("fpp", m) for m in MODELS] + [("ftg", m) for m in MODELS[:2]]
CHANGES = {"fused multiply-add": ("gaps", "fma"), "vector exp": ("fma", "fast"), "both": ("gaps", "fast")}
KEEP, SLOWER, ROUNDS, MIN_PAIRS = 1.02, 0.99, 6, 5
MAX_ROUND = 9  # rounds 7 to 9 count only against the engine before (docs/fast-math.md)


def read(path):
    """(stage, model, binary, round) -> tokens per second, for the runs that count."""
    speed, bad, head = {}, [], None
    for line in open(path, encoding="utf-8"):
        if line.startswith("RUN "):
            head = dict(re.findall(r"(\w+)=(\S+)", line.split(" args=")[0]))
            key = head["stage"], head["model"], head["bin"], int(head["round"])
            ok = int(head["peak_mC"]) < 75000 and head["throttled"] == "0x0" and head["killed"] == "0"
            if not ok:
                bad.append((*key, head["peak_mC"], head["throttled"], head["killed"]))
                head = None
        elif line.startswith("{") and head is not None:
            ts = json.loads(line).get("avg_ts")
            if ts is not None:
                assert key not in speed, f"two results for {key}"
                speed[key] = ts
    return speed, bad


def ratios(speed, stage, model, old, new):
    r = range(1, (MAX_ROUND if old == "gaps" else ROUNDS) + 1)
    return [speed[stage, model, new, k] / speed[stage, model, old, k]
            for k in r if (stage, model, new, k) in speed and (stage, model, old, k) in speed]


def verdict(cells):
    """cells: (stage, model) -> paired ratios of one change."""
    if any(len(q) < MIN_PAIRS for q in cells.values()):
        return "not decided: fewer than 5 valid pairs in a cell"
    med = {c: st.median(q) for c, q in cells.items()}
    if min(med.values()) < SLOWER:
        return "not kept: slower somewhere"
    big = [med["fpp", m] >= KEEP for m in MODELS[:2]]
    return "passes the 2 % rule" if all(big) else "mixed: only one 1.7B file gains 2 %" if any(big) else "not kept: under 2 %"


def main(path, *more):
    speed, bad = read(path)
    for p in more:
        extra, b = read(p)
        assert not speed.keys() & extra.keys()
        speed, bad = speed | extra, bad + b
    print(f"{len(speed)} runs count, {len(bad)} don't: {bad}\n")
    print("| Test | Model | before, tok/s | fused | fused + exp | " + " | ".join(CHANGES) + " |")
    print("|---|---|---:|---:|---:|" + "---|" * len(CHANGES))
    cells = {c: {} for c in CHANGES}
    for stage, model in CELLS:
        row = ["pp512, T=4" if stage == "fpp" else "tg48, T=2", model]
        for b in ("gaps", "fma", "fast"):
            v = [t for (s, m, x, _), t in speed.items() if (s, m, x) == (stage, model, b)]
            row.append(f"{st.median(v):.2f}" if v else "–")
        for name, (old, new) in CHANGES.items():
            q = cells[name][stage, model] = ratios(speed, stage, model, old, new)
            row.append(f"{st.median(q):.3f} [{min(q):.3f}, {max(q):.3f}]" + ("" if len(q) == ROUNDS else f", n={len(q)}") if q else "–")
        print("| " + " | ".join(row) + " |")
    print()
    for name in CHANGES:
        print(f"- {name}: {verdict(cells[name])}")


if __name__ == "__main__":
    main(*sys.argv[1:])
