"""The engine on main in one table: prompts from campaign v4p, generation from campaign v4g (METHOD.md §13).

report.py uses this once claims.toml says `v4g = true`. v4_generation.py decides what may be said; this file only words
it. Written while day 1 was running, before any speed of the campaign had been read, so that the outcome cannot shape
what is reported next to it. If all 480 runs are valid, the README's table shows this engine only, whatever came out;
if not, it stays as it was and says why.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import v4_generation as G
import v4_prompt as V
import v4_report as W
from baseline_table import BOOTSTRAP, ceiling_drift, cells, load

LOG = "data/raw/v4g-logs/v4g-chain.log"
OFF = "/fa-off"  # ends a fact's name when llama.cpp ran without flash attention
ALSO = "Generation has a campaign of its own, in the next section"  # in v4p's section of RESULTS.md
USED = re.compile(r"membw read T=\d 512 MiB|peakops sdot ")  # the ceilings that the README's table divides by
COLUMNS = {"old": "before", "new": "with", "llama": "llama.cpp", "llama_off": "llama.cpp, flash attention off"}


def _peak_mib(days: list[dict], key: tuple) -> float | None:
    kb = [x for d in days for x in d["cells"][key]["rss_kb"]]
    return float(np.median(kb)) / 1024 if kb else None


def _share(days: list[dict], m: str, test: str, t: int, ts: list[float]) -> float | None:
    """% of the ceiling measured in the same session, the mean of both days."""
    import report as R  # here, because report.py imports this module

    got = [R.share(d["ceil"], m, test, t, v) for d, v in zip(days, ts, strict=True)]
    return None if None in got else float(np.mean(got))


def read(root: Path, v4p: dict) -> dict:
    """{"problems", "cells", "days", "kernel", "drift", "rows"}; only problems are filled if a rule was broken.
    rows: (model, test) -> one comparison with llama.cpp, or two after the long prompt: flash attention on, then off."""
    import report as R

    raw = root / "data" / "raw"
    x = G.read(raw) | {"days": [], "kernel": [], "drift": [], "rows": {}}
    if v4p["problems"]:
        x |= {"problems": [*x["problems"], "campaign v4p, whose prompt speeds belong beside it, has none"], "cells": {}}
    if x["problems"]:
        return x
    folders = {"pp512": [raw / n for n in v4p["names"]], **{t: G.folders(raw, t) for t in G.PARTS}}
    data = {}
    for test, both in folders.items():
        data[test] = []
        for f in both:
            _, runs, ceil = load(f)
            data[test].append({"cells": cells(runs), "ceil": R.read_ceilings(ceil)})
            x["drift"] += [f"{f.name} {d}" for d in ceiling_drift(ceil)]
    parts = [(d, t, folders[t][d - 1]) for d in (1, 2) for t in G.PARTS]
    x["days"] = [W._day(f) | {"day": d, "test": t} for d, t, f in parts]
    x["kernel"] = W.kernel_lines(root / LOG, [f.name for _, _, f in parts])
    for m in R.MODELS:
        for test in R.TESTS:
            c = v4p["cells"][m] if test == "pp512" else x["cells"][test, m]
            rows = []
            for k in (k for k in ("llama", "llama_off") if k in c["best"]):
                row = {"off": k == "llama_off", "ratio": c[f"new_{k}"], "before": c["new_old"], "claim": True}
                for who, key in (("pinfer", "new"), ("llama", k)):
                    (e, t), ts = c["best"][key], c["ts"][key]
                    row[who] = {"engine": e, "t": t, "ts": ts, "mib": _peak_mib(data[test], (e, m, test, t)), "share": _share(data[test], m, test, t, ts)}
                rows.append(row)
            # METHOD.md §13: after the long prompt the claim is the smaller lead.
            least = min(rows, key=lambda r: r["ratio"]["ratio"])
            for r in rows:
                r["claim"] = r is least
            x["rows"][m, test] = rows
    return x


def facts(x: dict) -> dict[str, float | str]:
    """For claims.toml, all about the engine on main. K = <model>/<test>, with /fa-off for llama.cpp without flash attention:
    main_ratio/K (_lo, _hi, main_words), main_before_ratio/K (to the engine before), main_tok_s/<pinfer | llama>/K/day<1 | 2>,
    main_best_t/..., main_ceiling_pct/..., main_rss_ratio/<short | long>/<min | max>, against llama.cpp's default as in §11."""
    f: dict[str, float | str] = {}
    peak = {"short": [], "long": []}
    for (m, test), rows in x["rows"].items():
        for r in rows:
            k = f"{m}/{test}{OFF if r['off'] else ''}"
            q = r["ratio"]
            f |= {f"main_ratio/{k}": q["ratio"], f"main_ratio_lo/{k}": q["lo"], f"main_ratio_hi/{k}": q["hi"], f"main_words/{k}": q["words"]}
            for who in ("pinfer", "llama"):
                if who == "llama" or not r["off"]:
                    w = r[who]
                    f |= {f"main_tok_s/{who}/{k}/day{d}": v for d, v in enumerate(w["ts"], 1)} | {f"main_best_t/{who}/{k}": w["t"]}
                    if w["share"] is not None:
                        f[f"main_ceiling_pct/{who}/{k}"] = w["share"]
            if not r["off"]:
                b = r["before"]
                f |= {f"main_before_ratio/{k}": b["ratio"], f"main_before_ratio_lo/{k}": b["lo"], f"main_before_ratio_hi/{k}": b["hi"], f"main_before_words/{k}": b["words"]}
                if r["pinfer"]["mib"] and r["llama"]["mib"]:
                    peak["long" if "@d" in test else "short"].append(r["pinfer"]["mib"] / r["llama"]["mib"])
    for part, got in peak.items():
        for end, pick in (("min", min), ("max", max)):
            if got:
                v = pick(got)
                f[f"main_rss_ratio/{part}/{end}"] = v
                f[f"main_rss_words/{part}/{end}"] = "equal" if abs(v - 1) < 0.005 else "more" if v > 1 else "less"
    return f


def _why_not(x: dict) -> str:
    more = f" and {len(x['problems']) - 3} more" if len(x["problems"]) > 3 else ""
    return f"No speed is given, because the campaign broke a rule of METHOD.md §13: {'; '.join(x['problems'][:3])}{more}"


def again(x: dict | None) -> str:
    """What v4p's paragraph under the README's table says about generation, as long as that table shows the older engine."""
    return W.AGAIN if x is None else f"Its generation speed was measured too. {_why_not(x)}"


def _speeds(w: dict, off: bool = False, long: bool = False) -> str:
    build = [] if w["engine"] == V.NEW else [w["engine"].removeprefix("llama-").removesuffix("-fa-off")]
    flash = [f"flash attention {'off' if off else 'on'}"] if long and build else []
    return f"{w['ts'][0]:.2f} / {w['ts'][1]:.2f} ({', '.join([*build, str(w['t']), *flash])})"


def _pause(x: dict) -> str:
    """How far apart the two days were. The 12 h between them were dropped during day 1 (METHOD.md §13), and the report says so."""
    a, b = (([d[k] for d in x["days"] if d["day"] == n]) for n, k in ((1, "last"), (2, "first")))
    h = (min(b) - max(a)).total_seconds() / 3600
    if h >= V.MIN_GAP_H:
        return f"A day here is a session: day 2 began {h:.0f} h after day 1's last run had started."
    return (f"A day here is a session, and day 2 began {'directly' if h < 1 else f'only {h:.0f} h'} after day 1. So the two show less about how much a speed "
            f"changes from one day to the next than campaign v4p's, which lay at least {V.MIN_GAP_H} h apart. The plan had asked for that here too; it was "
            "changed during day 1, before any speed had been read (METHOD.md §13).")


def readme_table(x: dict, v4p: dict, name) -> list[str]:
    """What stands between the README's markers once the campaign is valid."""
    def pct(v):
        return "–" if v is None else f"{v:.0f} %"

    def mib(v):
        return "–" if v is None else f"{v:.0f}"

    invalid = max(d["invalid"] / d["attempts"] for d in (*x["days"], *v4p["days"]))
    L = [
        f"The engine on `main`, commit {W.WITH}, measured on two days with {V.N} valid runs per cell on each: prompts in campaign v4p "
        f"({' and '.join(f'`{n}`' for n in v4p['names'])}), generation in campaign v4g (`results-v4g-day1-*` and `results-v4g-day2-*`). "
        f"At most {invalid:.1%} of a part's attempts were invalid. In campaign v4g, a{_pause(x)[1:]} "
        "pp512 ran on 3 and 4 threads, tg128 on 1 and 2, and tg128@d2048 on 3: where campaign v3 had found every engine's best speed. The "
        "other thread counts were not measured again. Four threads after the long prompt were never measured in a full campaign, and that "
        "favours pinfer: [docs/RESULTS.md](docs/RESULTS.md) says why.", "",
        "| Model | Quant | Test | pinfer tok/s, day 1 / day 2 (T) | llama.cpp tok/s, day 1 / day 2 (build, T) | Ratio [95 % CI] | In words "
        "| % of ceiling, pinfer / llama.cpp | Peak RSS MiB, pinfer / llama.cpp |",
        "|" + "---|" * 9,
    ]
    for (m, test), rows in x["rows"].items():
        for r in rows:
            p, q, long = r["pinfer"], r["llama"], len(rows) > 1
            L.append(
                f"| {name(m)[0]} | {name(m)[1]} | {test} | {_speeds(p)} | {_speeds(q, r['off'], long)} "
                f"| {r['ratio']['ratio']:.3f} [{r['ratio']['lo']:.3f}, {r['ratio']['hi']:.3f}] | {r['ratio']['words'] if r['claim'] else 'not the claim'} "
                f"| {pct(p['share'])} / {pct(q['share'])} | {mib(p['mib'])} / {mib(q['mib'])} |"
            )
    return [
        *L, "",
        "Medians of each day. The ratio is pinfer / the faster llama.cpp b13385 build (OpenMP `default` or `pthread`; after the long prompt only "
        f"`pthread`), each at its best T: the geometric mean of the two days' ratios. A cell counts as faster or slower only from {V.DAY_SHIFT:.0%} on and if both days show it, and gets no claim if the days "
        "differ too much; parity means that the difference is smaller. **After the long prompt (tg128@d2048) the claim is the smaller of "
        "two leads:** against llama.cpp's default, flash attention on, and with it off. The ceiling is measured memory read bandwidth for tg "
        "and the measured SDOT peak for pp, at the same thread count; tg128@d2048 counts the KV cache that it reads as well.", "",
        f"{W.GATE.format(fast_math='docs/fast-math.md')} Both days, the engine before it ({W.BEFORE}) and that engine's full campaign on one "
        "to four threads: [docs/RESULTS.md](docs/RESULTS.md). Method: [docs/METHOD.md](docs/METHOD.md).",
    ]


def section(x: dict, order, name) -> list[str]:
    """The lines for RESULTS.md."""
    L = ["## The engine on main: generation with fused multiply-add", ""]
    gate = W.GATE.format(fast_math="fast-math.md")
    if x["problems"]:
        return [*L, f"{_why_not(x)}.", "", gate, ""]
    L += [f"Campaign v4g, five runs per cell on each of two days, all engines in the same campaign. Before: engine commit {W.BEFORE}, the one "
          f"in the tables above. With: {W.WITH}, which uses fused multiply-add in its f32 code. Each engine is taken at the build and thread "
          f"count that is fastest over both days (in brackets). {_pause(x)}", ""]
    for test, (_, threads, partners) in G.PARTS.items():
        rows = [m for m in order if (test, m) in x["cells"]]
        keys = ["old", "new", *partners]
        L += [f"### {test}", "", f"At T={' and '.join(map(str, threads))}. Median tok/s, day 1 / day 2:", "",
              "| Model | " + " | ".join(COLUMNS[k] for k in keys) + " |", "|" + "---|" * (len(keys) + 1)]
        for m in rows:
            c = x["cells"][test, m]
            said = []
            for k in keys:
                (e, t), (a, b) = c["best"][k], c["ts"][k]
                build = "" if e in G.PINFER else e.removeprefix("llama-").removesuffix("-fa-off") + ", "
                said.append(f"{a:.2f} / {b:.2f} ({build}{t})")
            L.append(f"| {' '.join(name(m))} | {' | '.join(said)} |")
        L += ["", "| Model | Comparison | Both days | Day 1 | Day 2 | In words |", "|" + "---|" * 6]
        for m in rows:
            for k, label in ((k, v) for k, v in G.NAMES.items() if k in x["cells"][test, m]):
                r = x["cells"][test, m][k]
                cols = [f"{q['ratio']:.3f} [{q['lo']:.3f}, {q['hi']:.3f}]" for q in (r, *r["days"])]
                L.append(f"| {' '.join(name(m))} | {label} | {' | '.join(cols)} | {r['words']} |")
        L.append("")
    L += [f"Ratios of medians, taken inside each day. Both days: their geometric mean, with a bootstrap 95 % CI ({BOOTSTRAP:,} resamples inside "
          "each day) that does not include the choice of T. A cell counts as faster or slower only if both days show it, and gets no claim if the "
          f"days' ratios differ by more than {V.DAY_SHIFT:.0%}. After the long prompt the claim against llama.cpp is the smaller of the two leads "
          "(METHOD.md §13).", "",
          "| Day | Part | Runs, IST | Attempts | Invalid | Hottest | Kernel log lines meanwhile |", "|" + "---|" * 7]
    for d, (lines, secs) in zip(x["days"], x["kernel"], strict=True):
        L.append(f"| {d['day']} | {d['test']} | {d['first']:%Y-%m-%d %H:%M} to {d['last']:%Y-%m-%d %H:%M} | {d['attempts']} | {d['invalid']} "
                 f"| {d['hottest']:.1f} °C | {lines} in {secs / 60:.0f} min |")
    used = [d for d in x["drift"] if USED.search(d)]
    L += ["", "The README's table divides by two ceilings, memory read at 512 MiB and the SDOT peak, measured before and after each part, campaign v4p's "
          f"included. {'These drifted by more than 3 %:' if used else 'Neither drifted by more than 3 %.'}", *([""] if used else []), *(f"- {d}" for d in used)]
    if n := len(x["drift"]) - len(used):
        L += ["", f"{n} other readings of the same tools drifted by more than that; no table uses them (`data/raw/*/ceilings`)."]
    same = len({b for d in x["days"] for b in d["boots"]}) == 1
    return [*L, "", "Both days ran without a reboot in between. " * same + gate, ""]
