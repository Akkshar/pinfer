"""Extra test E: is llama.cpp faster after a long prompt with flash attention off? (METHOD.md §11)

Written on 2026-12-26, before any run of campaign blocks C or E, so that the data cannot shape how it is read.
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
GATE_C = 75.0
INVALID_LIMIT = 0.10
SEED = 20270327


def problems(man: dict, runs: list[dict]) -> list[str]:
    """Why no number of this campaign may be published; empty if all 60 runs are valid and are what they claim to be."""
    out = []
    real = [r for r in runs if not r.get("warmup") and not (r.get("measure") or {}).get("stopped")]
    good = list({r["run_id"]: r for r in real if r["verdict"]["valid"]}.values())
    count = Counter((r["engine"], r["model"]) for r in good)
    models = sorted({m for _, m in count})
    if len(models) != MODEL_COUNT:
        out.append(f"{len(models)} of {MODEL_COUNT} models")
    out += [f"{e} {m}: {count[(e, m)]} of {N} valid runs" for m in models for e in (ON, OFF, PINFER) if count[(e, m)] != N]
    if other := sorted({e for e, _ in count} - {ON, OFF, PINFER}):
        out.append(f"unexpected engines: {', '.join(other)}")
    if not man.get("complete"):
        out.append("the campaign is not complete")
    if bad := len(real) - sum(r["verdict"]["valid"] for r in real):
        if bad > INVALID_LIMIT * len(real):
            out.append(f"{bad} of {len(real)} attempts invalid, over {INVALID_LIMIT:.0%}")
    for r in good:
        if r["threads"] != T or [x["test"] for x in r["results"]] != [TEST]:
            out.append(f"{r['run_id']}: not {TEST} at T={T}")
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
            f"ratio is only {each}, at T={T}.** Not measured for the other tests. ")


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
