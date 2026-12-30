"""Campaign v4p: what fused multiply-add gains when pinfer reads a prompt (docs/campaign-v4p.md).

Written before any run, so that the data cannot shape how it is read. The campaign runs on two days, because campaign v3
and its later extra tests differed by up to 3 % between days, more than the intervals inside one day show. So a ratio is
taken inside each day, both days are reported, and a gain counts only if both days show it.

    python harness/analysis/v4_prompt.py data/raw/results-v4p-day1 data/raw/results-v4p-day2
"""

from __future__ import annotations

import sys
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
from baseline_table import BOOTSTRAP, boot_ratio, cells, claim_words, load

OLD, NEW, LLAMA = "pinfer-v3", "pinfer-v4", ("llama-default", "llama-pthread")
ENGINES = (*LLAMA, OLD, NEW)
TEST, THREADS, N, MODEL_COUNT = "pp512", (3, 4), 5, 4
GATE_C, INVALID_LIMIT, SEED = 75.0, 0.10, 20270330
DAY_SHIFT = 0.03  # the two days' ratios may differ by this much
MIN_GAP_H = 12
MAX_DAY_H = 14  # a day resumed later than that is no longer one day (pi/v4-chain.sh allows 12 h to the last start)
DIFFER = "differs between the days"


def problems(man: dict, runs: list[dict], engines: tuple = ENGINES, threads: tuple = THREADS, test: str = TEST) -> list[str]:
    """Why no number may be published from this day; empty if all its runs are valid and are what they claim to be."""
    real = [r for r in runs if not r.get("warmup") and not (r.get("measure") or {}).get("stopped")]
    good = list({r["run_id"]: r for r in real if r["verdict"]["valid"]}.values())
    count = Counter((r["engine"], r["model"], r["threads"]) for r in good)
    models = sorted({m for _, m, _ in count})
    out = [] if len(models) == MODEL_COUNT else [f"{len(models)} of {MODEL_COUNT} models"]
    out += [f"{e} {m} T={t}: {count[(e, m, t)]} of {N} valid runs" for m in models for e in engines for t in threads if count[(e, m, t)] != N]
    if other := sorted({e for e, _, _ in count} - set(engines)):
        out.append(f"unexpected engines: {', '.join(other)}")
    if not man.get("complete"):
        out.append("the campaign is not complete")
    if (bad := len(real) - sum(r["verdict"]["valid"] for r in real)) > INVALID_LIMIT * len(real):
        out.append(f"{bad} of {len(real)} attempts invalid, over {INVALID_LIMIT:.0%}")
    for r in good:
        if r["threads"] not in threads or [x["test"] for x in r["results"]] != [test]:
            out.append(f"{r['run_id']}: not {test} at T={' or '.join(map(str, threads))}")
        if ((r.get("thermal") or {}).get("temp_c_max") or 0) >= GATE_C:
            out.append(f"{r['run_id']}: counted as valid at {GATE_C:.0f} °C or more")
    return out


def _files(man: dict) -> set[str]:
    return {repr(sorted((e, sorted(f.items())) for e, f in s["engine_files"].items())) for s in man["sessions"]}


def _start_h(runs: list[dict]) -> list[float]:
    return [r["start"]["laptop_utc_ms_est"] / 3.6e6 for r in runs]


def pair_problems(mans: list[dict], runs: list[list[dict]]) -> list[str]:
    """Both days must have used the same files and lie far enough apart to be two days."""
    out = [] if len(_files(mans[0]) | _files(mans[1])) == 1 else ["the engine files differ between the days"]
    a, b = _start_h(runs[0]), _start_h(runs[1])
    out += [f"day {i} took {max(h) - min(h):.1f} h, {MAX_DAY_H} allowed" for i, h in ((1, a), (2, b)) if max(h) - min(h) > MAX_DAY_H]
    gap = max(min(b) - max(a), min(a) - max(b))
    return out if gap >= MIN_GAP_H else [*out, f"only {gap:.1f} h between the days, {MIN_GAP_H} needed"]


def compare(x: list[list[float]], y: list[list[float]], who: str, key: str) -> dict:
    """x / y, each given as one list per day. The ratio is the geometric mean of the days' ratios of medians."""
    rng = np.random.default_rng([SEED, zlib.crc32(key.encode())])
    days = []
    for a, b in zip(x, y, strict=True):
        lo, hi = boot_ratio(a, b, rng)
        days.append({"ratio": float(np.median(a) / np.median(b)), "lo": lo, "hi": hi})
    log = np.zeros(BOOTSTRAP)
    for a, b in zip(x, y, strict=True):
        a_, b_ = np.asarray(a, float), np.asarray(b, float)
        log += np.log(np.median(a_[rng.integers(0, len(a_), (BOOTSTRAP, len(a_)))], axis=1))
        log -= np.log(np.median(b_[rng.integers(0, len(b_), (BOOTSTRAP, len(b_)))], axis=1))
    lo, hi = (float(v) for v in np.percentile(np.exp(log / len(x)), [2.5, 97.5]))
    ratio = float(np.exp(np.mean([np.log(d["ratio"]) for d in days])))
    words = claim_words(ratio, lo, hi, who)
    shift = max(d["ratio"] for d in days) / min(d["ratio"] for d in days) - 1
    one_side = all(d["lo"] > 1 for d in days) or all(d["hi"] < 1 for d in days)
    if shift > DAY_SHIFT or (words.endswith(("faster", "slower")) and not one_side):
        words = DIFFER
    return {"ratio": ratio, "lo": lo, "hi": hi, "words": words, "days": days, "shift": shift}


def read(day1: Path, day2: Path) -> dict:
    """{"problems", "cells": {model: {"best", "ts", "new_old", "new_llama", "old_llama"}}}; no cells if there is a problem."""
    if missing := [d.name for d in (day1, day2) if not (d / "runs.jsonl").exists()]:
        return {"problems": [f"{n}: it did not run" for n in missing], "cells": {}}
    mans, runs = zip(*((m, r) for m, r, _ in (load(day1), load(day2))), strict=True)
    bad = [f"{d.name}: {p}" for d, m, r in zip((day1, day2), mans, runs, strict=True) for p in problems(m, r)]
    if bad := bad or pair_problems(list(mans), list(runs)):
        return {"problems": bad, "cells": {}}
    got, out = [cells(r) for r in runs], {}
    for m in sorted({k[1] for k in got[0]}):
        ts = {(e, t): [g[(e, m, TEST, t)]["ts"] for g in got] for e in ENGINES for t in THREADS}

        def best(*engines: str) -> tuple[str, int]:
            """The fastest build and thread count over both days, so both days compare the same thing."""
            return max(((e, t) for e in engines for t in THREADS), key=lambda k: float(np.exp(np.mean([np.log(np.median(d)) for d in ts[k]]))))  # noqa: B023

        b = {"old": best(OLD), "new": best(NEW), "llama": best(*LLAMA)}
        out[m] = {
            "best": b,
            "ts": {k: [float(np.median(d)) for d in ts[v]] for k, v in b.items()},
            "new_old": compare(ts[b["new"]], ts[b["old"]], "with fused multiply-add", f"new/old {m}"),
            "new_llama": compare(ts[b["new"]], ts[b["llama"]], "pinfer", f"new/llama {m}"),
            "old_llama": compare(ts[b["old"]], ts[b["llama"]], "pinfer", f"old/llama {m}"),
        }
    return {"problems": [], "cells": out}


def table(x: dict) -> list[str]:
    if x["problems"]:
        return ["No number of this campaign may be published:", "", *(f"- {p}" for p in x["problems"])]
    names = {"new_old": "with / before", "new_llama": "with / llama.cpp", "old_llama": "before / llama.cpp"}
    out = ["| Model | Comparison | Both days [95 %] | Day 1 | Day 2 | In words |", "|---|---|---|---|---|---|"]
    for m, c in x["cells"].items():
        for k, label in names.items():
            r = c[k]
            one = [f"{d['ratio']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]" for d in r["days"]]
            out.append(f"| {m} | {label} | {r['ratio']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] | {one[0]} | {one[1]} | {r['words']} |")
    return out


if __name__ == "__main__":
    result = read(Path(sys.argv[1]), Path(sys.argv[2]))
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(table(result)))
    sys.exit(bool(result["problems"]))
