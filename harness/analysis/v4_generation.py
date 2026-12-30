"""Campaign v4g: how fast the engine on main generates text (docs/campaign-v4g.md, METHOD.md §13).

Written before any run. The rules are campaign v4p's (v4_prompt.py): ratios inside one day, both days reported, and a
gain only if both days show it. New here: a day has two parts, tg128 and tg128@d2048, and one bad part voids them all.

    python harness/analysis/v4_generation.py [data/raw]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import v4_prompt as V
from baseline_table import cells, load

LONG = "tg128@d2048"
MIN_GAP_H = 0  # campaign v4p's 12 h, until the user dropped them on 2026-12-31, during day 1 and before any speed had been read (§13)
PINFER = (V.OLD, V.NEW)
# test: (folder suffix, thread counts, {name of a comparison partner: its engines})
PARTS = {
    "tg128": ("tg128", (1, 2), {"llama": V.LLAMA}),
    LONG: ("d2048", (3,), {"llama": ("llama-pthread",), "llama_off": ("llama-pthread-fa-off",)}),
}
NAMES = {
    "new_old": "with / before", "new_llama": "with / llama.cpp", "new_llama_off": "with / llama.cpp, flash attention off",
    "old_llama": "before / llama.cpp", "old_llama_off": "before / llama.cpp, flash attention off",
}


def engines(test: str) -> tuple[str, ...]:
    return (*(e for es in PARTS[test][2].values() for e in es), *PINFER)


def folders(raw: Path, test: str) -> list[Path]:
    return [raw / f"results-v4g-day{d}-{PARTS[test][0]}" for d in (1, 2)]


def _pinfer(man: dict) -> set[str]:
    """Which files the two pinfer engines were, over all sessions."""
    return {json.dumps({e: s["engine_files"].get(e) for e in PINFER}, sort_keys=True) for s in man["sessions"]}


def problems(got: dict[str, list[tuple[dict, list[dict]]]], v4p: dict) -> list[str]:
    """Why no number may be published; empty only if all 480 runs count. got: test -> (manifest, runs) of both days."""
    out = []
    for test, days in got.items():
        for d, (man, runs) in enumerate(days, 1):
            bad = V.problems(man, runs, engines(test), PARTS[test][1], test)
            for r in runs:
                if r["engine"].startswith("llama") and r["verdict"]["valid"] and not r.get("warmup"):
                    want = int(not r["engine"].endswith("fa-off"))
                    if any((x.get("raw") or {}).get("flash_attn") != want for x in r["results"]):
                        bad.append(f"{r['run_id']}: llama-bench does not report flash_attn {want}")
            out += [f"day {d}, {test}: {p}" for p in bad]
        if len(V._files(days[0][0]) | V._files(days[1][0])) != 1:
            out.append(f"{test}: the engine files differ between the days")
    if out:
        return out
    # The README puts these speeds beside v4p's prompt speeds, as one engine's: so it must be the same file.
    if any(_pinfer(man) != _pinfer(v4p) for days in got.values() for man, _ in days):
        out.append("the pinfer builds are not the ones that campaign v4p measured")
    a, b = (V._start_h([r for days in got.values() for r in days[d][1]]) for d in (0, 1))
    out += [f"day {i} took {max(h) - min(h):.1f} h, {V.MAX_DAY_H} allowed" for i, h in ((1, a), (2, b)) if max(h) - min(h) > V.MAX_DAY_H]
    if (gap := min(b) - max(a)) < MIN_GAP_H:
        out.append(f"day 2 began {-gap:.1f} h before day 1's last run")
    return out


def read(raw: Path) -> dict:
    """{"problems", "cells": {(test, model): {"best", "ts", "new_old", "new_llama", ...}}}; no cells if there is a problem."""
    if missing := [d.name for t in PARTS for d in folders(raw, t) if not (d / "runs.jsonl").exists()]:
        return {"problems": [f"{n}: it did not run" for n in missing], "cells": {}}
    got = {t: [load(d)[:2] for d in folders(raw, t)] for t in PARTS}
    v4p = json.loads((raw / "results-v4p-day1" / "manifest.json").read_text(encoding="utf-8"))
    if bad := problems(got, v4p):
        return {"problems": bad, "cells": {}}
    out = {}
    for test, (_, threads, partners) in PARTS.items():
        days = [cells(runs) for _, runs in got[test]]
        for m in sorted({k[1] for k in days[0]}):
            ts = {(e, t): [g[(e, m, test, t)]["ts"] for g in days] for e in engines(test) for t in threads}

            def best(names: tuple[str, ...]) -> tuple[str, int]:
                """The fastest build and thread count over both days, so both days compare the same thing."""
                return max(((e, t) for e in names for t in threads), key=lambda k: float(np.exp(np.mean([np.log(np.median(d)) for d in ts[k]]))))  # noqa: B023

            b = {"old": best((V.OLD,)), "new": best((V.NEW,)), **{k: best(e) for k, e in partners.items()}}
            c = {"best": b, "ts": {k: [float(np.median(d)) for d in ts[v]] for k, v in b.items()}}
            c["new_old"] = V.compare(ts[b["new"]], ts[b["old"]], "with fused multiply-add", f"new/old {test} {m}")
            for who in ("new", "old"):
                for k in partners:
                    c[f"{who}_{k}"] = V.compare(ts[b[who]], ts[b[k]], "pinfer", f"{who}/{k} {test} {m}")
            out[test, m] = c
    return {"problems": [], "cells": out}


def table(x: dict) -> list[str]:
    if x["problems"]:
        return ["No number of this campaign may be published:", "", *(f"- {p}" for p in x["problems"])]
    out = ["| Test | Model | Comparison | Both days [95 %] | Day 1 | Day 2 | In words |", "|---|---|---|---|---|---|---|"]
    for (test, m), c in x["cells"].items():
        for k in (k for k in NAMES if k in c):
            r = c[k]
            one = [f"{d['ratio']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]" for d in r["days"]]
            out.append(f"| {test} | {m} | {NAMES[k]} | {r['ratio']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] | {one[0]} | {one[1]} | {r['words']} |")
    return out


if __name__ == "__main__":
    result = read(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw"))
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(table(result)))
    sys.exit(bool(result["problems"]))
