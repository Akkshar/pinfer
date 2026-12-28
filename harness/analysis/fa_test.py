"""Extra tests E, F, G: is llama.cpp faster with flash attention off? (METHOD.md §11)

E, after a long prompt: written on 2026-12-26, before any run of campaign blocks C or E, so that the data cannot shape how
it is read. F and G, for short prompts: the functions named short_*, written on 2026-12-27, before any run of F or G.
report.py calls it for one section of RESULTS.md and for the fa_* facts of claims.toml. Its cells never enter the
other tables. All ratios are taken inside this one campaign.
"""

from __future__ import annotations

import zlib
from collections import Counter
from pathlib import Path

import numpy as np
from baseline_table import BOOTSTRAP, boot_ratio, cells, claim_words, load, quartiles

ON, OFF, PINFER = "llama-pthread", "llama-pthread-fa-off", "pinfer"
FLASH = {ON: 1, OFF: 0}  # what llama-bench writes into its own output
TEST, T, N, MODEL_COUNT = "tg128@d2048", 3, 5, 4
SHORT = {"tg128": (1, 2), "pp512": (3, 4)}  # tests F and G: the thread counts at which any engine was fastest in blocks A and B
GATE_C = 75.0
INVALID_LIMIT = 0.10
SEED = 20270327


def problems(man: dict, runs: list[dict], test: str = TEST, threads: tuple = (T,)) -> list[str]:
    """Why no number of this campaign may be published; empty if all its runs are valid and are what they claim to be."""
    out = []
    real = [r for r in runs if not r.get("warmup") and not (r.get("measure") or {}).get("stopped")]
    good = list({r["run_id"]: r for r in real if r["verdict"]["valid"]}.values())
    count = Counter((r["engine"], r["model"], r["threads"]) for r in good)
    models = sorted({m for _, m, _ in count})
    if len(models) != MODEL_COUNT:
        out.append(f"{len(models)} of {MODEL_COUNT} models")
    out += [f"{e} {m} T={t}: {count[(e, m, t)]} of {N} valid runs" for m in models for e in (ON, OFF, PINFER) for t in threads if count[(e, m, t)] != N]
    if other := sorted({e for e, _, _ in count} - {ON, OFF, PINFER}):
        out.append(f"unexpected engines: {', '.join(other)}")
    if not man.get("complete"):
        out.append("the campaign is not complete")
    if bad := len(real) - sum(r["verdict"]["valid"] for r in real):
        if bad > INVALID_LIMIT * len(real):
            out.append(f"{bad} of {len(real)} attempts invalid, over {INVALID_LIMIT:.0%}")
    for r in good:
        if r["threads"] not in threads or [x["test"] for x in r["results"]] != [test]:
            out.append(f"{r['run_id']}: not {test} at T={' or '.join(map(str, threads))}")
        if r["engine"] in FLASH and any((x.get("raw") or {}).get("flash_attn") != FLASH[r["engine"]] for x in r["results"]):
            out.append(f"{r['run_id']}: llama-bench does not report flash_attn {FLASH[r['engine']]}")
        if ((r.get("thermal") or {}).get("temp_c_max") or 0) > GATE_C:
            out.append(f"{r['run_id']}: counted as valid above {GATE_C:.0f} °C")
    return out


def _ratio(x: list[float], y: list[float], who: str, key: str) -> dict:
    lo, hi = boot_ratio(x, y, np.random.default_rng([SEED, zlib.crc32(key.encode())]))
    r = float(np.median(x) / np.median(y))
    return {"ratio": r, "lo": lo, "hi": hi, "words": claim_words(r, lo, hi, who)}


def read(root: Path, name: str) -> dict:
    """{"name", "problems", "cells": {model: {"ts", "off_on", "pinfer_off", "off_faster"}}}; no cells if there is a problem."""
    raw = root / "data" / "raw" / name
    if not (raw / "runs.jsonl").exists():
        return {"name": name, "problems": ["it did not run"], "cells": {}}
    man, runs, _ = load(raw)
    bad = problems(man, runs)
    if bad:
        return {"name": name, "problems": bad, "cells": {}}
    got, out = cells(runs), {}
    for m in sorted({k[1] for k in got}):
        ts = {e: got[(e, m, TEST, T)]["ts"] for e in (PINFER, ON, OFF)}
        off_on = _ratio(ts[OFF], ts[ON], "off", f"off/on {m}")
        out[m] = {"ts": ts, "off_on": off_on, "pinfer_off": _ratio(ts[PINFER], ts[OFF], PINFER, f"pinfer/off {m}"),
                  "off_faster": off_on["words"] == "off faster"}
    return {"name": name, "problems": [], "cells": out}


def facts(x: dict) -> dict[str, float | str]:
    """For claims.toml: fa_ratio/off_on/<model>, fa_ratio/pinfer_off/<model>, with _lo, _hi and fa_words/;
    fa_tok_s/{pinfer,on,off}/<model>; fa_saved_ms/{min,max}: how much less time a token takes with it off, over the models."""
    f: dict[str, float | str] = {}
    saved = [1000 * float(1 / np.median(c["ts"][ON]) - 1 / np.median(c["ts"][OFF])) for c in x["cells"].values()]
    if saved:
        f |= {"fa_saved_ms/min": min(saved), "fa_saved_ms/max": max(saved)}
    for m, c in x["cells"].items():
        f |= {f"fa_tok_s/{who}/{m}": float(np.median(c["ts"][e])) for who, e in (("pinfer", PINFER), ("on", ON), ("off", OFF))}
        for k in ("off_on", "pinfer_off"):
            r = c[k]
            f |= {f"fa_ratio/{k}/{m}": r["ratio"], f"fa_ratio_lo/{k}/{m}": r["lo"], f"fa_ratio_hi/{k}/{m}": r["hi"], f"fa_words/{k}/{m}": r["words"]}
    return f


def note(x: dict, order, name) -> str:
    """One sentence for under the README's table, which shows the ratios against the default; "" if off is faster nowhere."""
    slow = [m for m in order if m in x["cells"] and x["cells"][m]["off_faster"]]
    if not slow:
        return ""
    each = ", ".join(f"{x['cells'][m]['pinfer_off']['ratio']:.3f} ({' '.join(name(m))})" for m in slow)
    return (f"**{TEST} compares with llama.cpp's default, flash attention on. With it off, llama.cpp is faster there, and pinfer's "
            f"ratio is only {each}, at T={T}.** ")


def section(x: dict, order, name) -> list[str]:
    """The lines for RESULTS.md. `order`: the models; `name`: model -> (size, format)."""
    L = ["## Extra test: llama.cpp with flash attention off", ""]
    if x["problems"]:
        return L + [f"The setting was not measured: `{x['name']}` has no complete set of valid runs, so none of its numbers is given "
                    f"(METHOD.md §11). Reason: {'; '.join(x['problems'][:3])}.", ""]
    L += [f"Everywhere else llama.cpp runs with its default, flash attention on. `{x['name']}` compares both settings after a 2048-token "
          f"prompt ({TEST}, pthread build, T={T}, {N} runs per cell), with pinfer in the same campaign. Median [Q1–Q3] tok/s; ratios of "
          f"medians with a bootstrap 95 % CI ({BOOTSTRAP:,} resamples).", "",
          "| Model | pinfer | llama.cpp, on | llama.cpp, off | off / on | off is | pinfer / off | pinfer is |", "|" + "---|" * 8]

    def speed(v: list[float]) -> str:
        q1, q2, q3 = quartiles(v)
        return f"{q2:.2f} [{q1:.2f}–{q3:.2f}]"

    def rat(r: dict) -> str:
        return f"{r['ratio']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]"

    for m in (m for m in order if m in x["cells"]):
        c = x["cells"][m]
        L.append(f"| {' '.join(name(m))} | {speed(c['ts'][PINFER])} | {speed(c['ts'][ON])} | {speed(c['ts'][OFF])} "
                 f"| {rat(c['off_on'])} | {c['off_on']['words'].removeprefix('off ')} | {rat(c['pinfer_off'])} | {c['pinfer_off']['words'].removeprefix('pinfer ')} |")
    faster = [" ".join(name(m)) for m in order if m in x["cells"] and x["cells"][m]["off_faster"]]
    L += ["", f"Turning flash attention off makes llama.cpp faster here for {', '.join(faster)}: for these, the README and the write-up also give "
          "pinfer's ratio against that setting." if faster else
          "Turning flash attention off does not make llama.cpp faster in any of the four cells, by the rule of METHOD.md §9 "
          "(at least 3 %, and an interval that excludes 1).", ""]
    return L


# ---- tests F and G: short prompts ----


def short_read(root: Path, name: str, test: str) -> dict:
    """Like read(), for `test` at SHORT[test]: every engine at its own fastest thread count, "T": {engine: T}.

    off_counts: the whole interval of off / on lies above 1. That is stricter than E's rule, which also asks for 3 %."""
    raw = root / "data" / "raw" / name
    if not (raw / "runs.jsonl").exists():
        return {"name": name, "test": test, "problems": ["it did not run"], "cells": {}}
    man, runs, _ = load(raw)
    if bad := problems(man, runs, test, SHORT[test]):
        return {"name": name, "test": test, "problems": bad, "cells": {}}
    got, out = cells(runs), {}
    for m in sorted({k[1] for k in got}):
        best = {e: max(SHORT[test], key=lambda t: float(np.median(got[(e, m, test, t)]["ts"]))) for e in (PINFER, ON, OFF)}
        ts = {e: got[(e, m, test, t)]["ts"] for e, t in best.items()}
        off_on = _ratio(ts[OFF], ts[ON], "off", f"off/on {m} {test}")
        out[m] = {"ts": ts, "T": best, "off_on": off_on, "pinfer_off": _ratio(ts[PINFER], ts[OFF], PINFER, f"pinfer/off {m} {test}"),
                  "pinfer_on": _ratio(ts[PINFER], ts[ON], PINFER, f"pinfer/on {m} {test}"),  # not planned: a repeat of A/B's comparison
                  "off_counts": off_on["lo"] > 1}
    return {"name": name, "test": test, "problems": [], "cells": out}


def short_facts(x: dict) -> dict[str, float | str]:
    """As facts(), with /<test> at the end of every name."""
    f: dict[str, float | str] = {}
    for m, c in x["cells"].items():
        k = f"{m}/{x['test']}"
        f |= {f"fa_tok_s/{who}/{k}": float(np.median(c["ts"][e])) for who, e in (("pinfer", PINFER), ("on", ON), ("off", OFF))}
        for which in ("off_on", "pinfer_off", "pinfer_on"):
            r = c[which]
            f |= {f"fa_ratio/{which}/{k}": r["ratio"], f"fa_ratio_lo/{which}/{k}": r["lo"], f"fa_ratio_hi/{which}/{k}": r["hi"], f"fa_words/{which}/{k}": r["words"]}
    return f


def short_note(xs: list[dict], order, name) -> str:
    """For under the README's table: pinfer's ratio in every short cell where off counts, and which tests were not measured."""
    out = ""
    for x in xs:
        if x["problems"]:
            continue
        hit = [m for m in order if m in x["cells"] and x["cells"][m]["off_counts"]]
        each = ", ".join(f"{x['cells'][m]['pinfer_off']['ratio']:.3f} ({' '.join(name(m))})" for m in hit)
        out += (f"**In {x['test']}, llama.cpp is also faster with flash attention off for {len(hit)} of {len(x['cells'])} models, and pinfer's ratio "
                f"against that is {each}.** " if hit else f"In {x['test']}, turning it off doesn't make llama.cpp faster. ")
    missing = [t for t in SHORT if not any(x["test"] == t and not x["problems"] for x in xs)]
    return out + (f"Not measured with flash attention off: {', '.join(missing)}. " if missing else "")


def short_section(x: dict, order, name) -> list[str]:
    """The lines for RESULTS.md."""
    test, threads = x["test"], " or ".join(map(str, SHORT[x["test"]]))
    L = [f"## Extra test: llama.cpp with flash attention off, {test}", ""]
    if x["problems"]:
        return L + [f"The setting was not measured for {test}: `{x['name']}` has no complete set of valid runs, so none of its numbers is given "
                    f"(METHOD.md §11). Reason: {'; '.join(x['problems'][:3])}.", ""]
    L += [f"`{x['name']}`, {test}, pthread build, {N} runs per cell, with pinfer in the same campaign. Every engine is at its own fastest thread "
          f"count of T={threads} (in brackets); other thread counts were not measured. Median [Q1–Q3] tok/s; ratios of medians with a bootstrap "
          f"95 % CI ({BOOTSTRAP:,} resamples), which does not include the choice of T.", "",
          "| Model | pinfer | llama.cpp, on | llama.cpp, off | off / on | off counts as faster | pinfer / off | pinfer is | pinfer / on, a repeat |", "|" + "---|" * 9]
    for m in (m for m in order if m in x["cells"]):
        c = x["cells"][m]

        def speed(e: str, c=c) -> str:
            q1, q2, q3 = quartiles(c["ts"][e])
            return f"{q2:.2f} [{q1:.2f}–{q3:.2f}] ({c['T'][e]})"

        def rat(r: dict) -> str:
            return f"{r['ratio']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]"

        L.append(f"| {' '.join(name(m))} | {speed(PINFER)} | {speed(ON)} | {speed(OFF)} | {rat(c['off_on'])} | {'yes' if c['off_counts'] else 'no'} "
                 f"| {rat(c['pinfer_off'])} | {c['pinfer_off']['words'].removeprefix('pinfer ')} | {rat(c['pinfer_on'])} |")
    return L + ["", "The last column wasn't part of the plan. It repeats the comparison of the main table with fewer runs and one llama.cpp build.",
                "", "Off counts as faster if the whole interval of off / on lies above 1 (METHOD.md §11, tests F and G). Then the README and the "
                "write-up give pinfer's ratio against that setting too.", ""]
