"""Generate the result tables and the roofline from raw campaign data (PLAN.md §4.6, §5.2; METHOD.md §9).

    uv run python report.py            rewrite the generated files
    uv run python report.py --check    exit 1 if a committed file differs from what the raw data gives

`claims.toml` ([report]) names the campaigns and profile logs. Everything is
computed from `data/raw/`, with the one exception named below. Written:

* README.md, the table between the `results:begin/end` markers;
* docs/RESULTS.md: every cell, the ratios, the validity report, load times;
* docs/ROOFLINE.md and docs/roofline.svg: both phases against the measured
  ceilings, and pinfer's per-op breakdown;
* docs/fig-*.svg: the figures of docs/writeup-1.md (harness/figures.py). The
  perplexity one reads `quality`, the only derived file used.

Optional keys of [report]: `version` (the campaign's name in the text, v1 if
absent); `threads`, the planned thread counts of a test that was not planned at
all four, and `not_planned`, why; `sources`, hand-written files that must name the campaigns; `before`, the campaigns of an older pinfer
build, whose speeds docs/RESULTS.md shows beside the new ones, without a ratio
(METHOD.md §10); `v4p` and `v4g`, the engine on main: two days of prompts, and `true` once its generation campaign
is in data/raw. If that one is valid, the README's table shows this engine instead (METHOD.md §13).

`facts()` gives every number under a name; claims.py checks the prose with it.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tomllib
import zlib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "analysis"))
import fa_test  # noqa: E402
import llama_pieces  # noqa: E402
import v4_main  # noqa: E402
import v4_report  # noqa: E402
import llama_profile  # noqa: E402
from baseline_table import (  # noqa: E402
    BOOTSTRAP,
    boot_ratio,
    ceiling_drift,
    ceilings_summary,
    cells,
    claim_words,
    fmt_size,
    load,
    quartiles,
)
from m6_roofline import is_product  # noqa: E402, F401  (used by figures.py)
from m6_roofline import report as op_table  # noqa: E402
from m6_table import LLAMA, STREAMED  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEED = 20270305
PINFER = "pinfer"
MODELS = ("qwen3-0.6b-q8_0", "qwen3-0.6b-q4_0", "qwen3-1.7b-q8_0", "qwen3-1.7b-q4_0")
TESTS = ("pp512", "tg128", "tg128@d2048")
THREADS = (1, 2, 3, 4)
N_REQUIRED = 10  # valid runs per cell, D4
INVALID_LIMIT = 0.10  # share of attempts, D4
BEGIN, END = "<!-- results:begin (harness/report.py; do not edit) -->", "<!-- results:end -->"


def layer_weights(model: str) -> int:
    """Weights of the 28 layers' matrices: q, k, v, o, gate, up, down (no head, no embedding)."""
    dim, ffn = (1024, 3072) if "0.6b" in model else (2048, 6144)
    heads = 16 * 128  # both sizes: 16 heads and 8 KV heads of 128
    return 28 * (2 * dim * heads + 2 * dim * heads // 2 + 3 * dim * ffn)


def head_weights(model: str) -> int:
    return 151_936 * (1024 if "0.6b" in model else 2048)


def read_bytes(model: str, test: str) -> float:
    """Bytes a generated token reads: the weights and, after a filled cache, the KV cache in f16 at the mean depth of
    the 128 tokens (METHOD.md §11). Without a filled cache the KV part is about 2 % at most and is left out, as §9 says."""
    depth = int(test.partition("@d")[2] or 0)
    return STREAMED[model] + (28 * 2 * 8 * 128 * 2 * (depth + 64) if depth else 0)


@dataclass
class Ceilings:
    """One campaign's ceilings: medians over its session starts and ends."""

    levels: dict[int, dict[int, float]]  # read, GB/s, by T and size
    sdot: dict[int, float]  # GOP/s by T

    @property
    def membw(self) -> dict[int, float]:
        """Read at the largest size, by T."""
        return {t: by[max(by)] for t, by in self.levels.items()}


@dataclass
class Data:
    cfg: dict
    manifests: list[dict]
    runs: list[dict]
    cells: dict
    source: dict  # cell -> its campaign
    ceil: dict[str, Ceilings]  # by campaign: blocks may run on different days and boots
    drift: list[str]
    profs: list[tuple[str, dict]] = field(default_factory=list)
    loads: list[dict] = field(default_factory=list)
    before: Data | None = None  # an older build's campaigns
    fa: dict | None = None  # extra test E, which no other table reads
    fa_short: list[dict] = field(default_factory=list)  # extra tests F and G, likewise
    v4p: dict | None = None  # campaign v4p, the newer engine's prompts, likewise
    v4g: dict | None = None  # campaign v4g, its generation; if it is valid, the README's table shows that engine only
    pieces: dict = field(default_factory=dict)  # facts of the exploratory test in docs/llama-four-threads.md, for the texts only
    llama_prof: dict = field(default_factory=dict)  # llama_profile.py's facts, for the write-up's section 9


def read_prof_log(path: Path) -> list[tuple[str, dict]]:
    """(model, record) of every profile line; the model is on the label line before it."""
    model, out = None, []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if m := re.match(r"prof model=(\S+)", line):
            model = m.group(1)
        elif m := re.match(r"flags: q=(q\d_0) T=\d+ prof$", line):  # M7 window 1: 1.7B only
            model = f"qwen3-1.7b-{m.group(1)}"
        elif line.startswith('{"tool":"pinfer prof"'):
            if model is None:
                raise ValueError(f"{path}: a profile line without a model label")
            out.append((model, json.loads(line)))
    return out


def read_ceilings(records: list[dict]) -> Ceilings:
    mb, pk = ceilings_summary(records)
    levels = defaultdict(dict)
    for (kern, t, size), v in mb.items():
        if kern == "read":
            levels[t][size] = float(np.median(v))
    sdot = {t: float(np.median([r["gops_median"] for r in v])) for (kern, t), v in pk.items() if kern == "sdot"}
    for t in THREADS:  # a spec may measure sdot at T=1 and 4 only
        if t not in sdot and 1 in sdot:
            sdot[t] = t * sdot[1]
    return Ceilings(dict(levels), sdot)


def gather(root: Path = ROOT) -> Data:
    cfg = tomllib.loads((root / "claims.toml").read_text(encoding="utf-8"))["report"]
    for test, threads in cfg.get("threads", {}).items():
        if test not in TESTS or not threads or not set(threads) <= set(THREADS):
            raise ValueError(f"[report].threads: {test} = {threads}")
        if set(threads) != set(THREADS) and not cfg.get("not_planned"):
            raise ValueError("[report].threads leaves cells out; not_planned must say why")
    if v := cfg.get("version"):  # an old build's profile must not explain a new build's speeds
        extras = "data/raw/m9-extras/" if v == "v1" else f"data/raw/m9{v}-extras/"
        if bad := [p for p in cfg.get("prof_logs", []) + cfg.get("load_logs", []) if not p.startswith(extras)]:
            raise ValueError(f"[report]: {bad[0]} is not from campaign {v} ({extras})")
    d = campaigns(root, cfg, cfg["campaigns"])
    if cfg.get("before"):
        d.before = campaigns(root, cfg, cfg["before"])
    if cfg.get("fa_test"):
        d.fa = fa_test.read(root, cfg["fa_test"])
    if cfg.get("llama_profile"):
        d.llama_prof = llama_profile.facts(root / cfg["llama_profile"])
    d.fa_short = [fa_test.short_read(root, n, test) for test, n in cfg.get("fa_short", {}).items()]
    if cfg.get("v4p"):
        d.v4p = v4_report.read(root, cfg["v4p"])
    if cfg.get("v4g"):
        if not d.v4p:
            raise ValueError("[report].v4g needs v4p: the README's table shows both as one engine")
        d.v4g = v4_main.read(root, d.v4p)
    if cfg.get("pieces"):
        d.pieces = llama_pieces.facts(root / "data" / "raw" / cfg["pieces"])
    for p in cfg.get("prof_logs", []):
        d.profs += read_prof_log(root / p)
    for p in cfg.get("load_logs", []):
        for line in (root / p).read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("load {"):
                d.loads.append(json.loads(line[5:]))
    return d


def campaigns(root: Path, cfg: dict, names: list[str]) -> Data:
    manifests, runs, ceil, allcells, source, drift = [], [], {}, {}, {}, []
    for name in names:
        man, rs, ce = load(root / "data" / "raw" / name)
        if man.get("kind") != "results":
            raise ValueError(f"{name}: kind {man.get('kind')} is never reported as a result")
        cs = cells(rs)
        if dup := cs.keys() & allcells.keys():
            raise ValueError(f"{name}: cells also in another campaign: {sorted(dup)[:3]}")
        manifests.append(man)
        runs += rs
        ceil[name] = read_ceilings(ce)
        allcells |= cs
        source |= dict.fromkeys(cs, name)
        drift += [f"{name} {d}" for d in ceiling_drift(ce)]
    return Data(cfg, manifests, runs, allcells, source, ceil, drift)


def nc(d: Data) -> int:
    """How many prompt tokens pinfer's GEMM serves with one read of the weights: the third number of its blocking."""
    got = {int(b.split(",")[2]) for r in d.runs if r["engine"] == PINFER for x in r.get("results") or []
           if (b := (x.get("raw") or {}).get("gemm_blocking"))}
    if len(got) > 1:
        raise ValueError(f"pinfer ran with different prompt blockings: {sorted(got)}")
    return got.pop() if got else 64


def deep(d: Data) -> bool:
    """Is there a cell that starts from a filled KV cache?"""
    return any("@d" in k[2] for k in d.cells)


def planned(d: Data, test: str) -> tuple[int, ...]:
    """The thread counts the campaign plans for a test."""
    return tuple(d.cfg.get("threads", {}).get(test, THREADS))


def ts(d: Data, engine: str, model: str, test: str, t: int) -> list[float]:
    return (d.cells.get((engine, model, test, t)) or {}).get("ts", [])


def med(x: list[float]) -> float:
    return float(np.median(x))


def best(d: Data, engines, model: str, test: str, threads=THREADS):
    """(engine, T) with the highest median, or None."""
    got = [(med(v), e, t) for e in engines for t in threads if (v := ts(d, e, model, test, t))]
    return max(got)[1:] if got else None


def ratio(d: Data, a: tuple[str, int], b: tuple[str, int], model: str, test: str) -> dict:
    """Ratio of medians a/b with its CI. The seed depends on the cells only, not on the order of the tables."""
    x, y = ts(d, a[0], model, test, a[1]), ts(d, b[0], model, test, b[1])
    rng = np.random.default_rng([SEED, zlib.crc32(f"{a}{b}{model}{test}".encode())])
    lo, hi = boot_ratio(x, y, rng)
    r = med(x) / med(y)
    return {"ratio": r, "lo": lo, "hi": hi, "words": claim_words(r, lo, hi, a[0]), "a": a, "b": b}


def ceiling_pct(d: Data, engine: str, model: str, test: str, t: int) -> float | None:
    """Decode: the bytes read against membw read at T. Prefill: matrix ops against the SDOT peak at T.
    Both ceilings are those of the cell's own campaign."""
    v = ts(d, engine, model, test, t)
    if not v:
        return None
    return share(d.ceil[d.source[(engine, model, test, t)]], model, test, t, med(v))


def share(c: Ceilings, model: str, test: str, t: int, tok_s: float) -> float | None:
    """A speed as % of the ceiling; None if that ceiling was not measured."""
    if test.startswith("tg"):
        return 100 * tok_s * read_bytes(model, test) / 1e9 / c.membw[t] if t in c.membw else None
    return 100 * tok_s * 2 * layer_weights(model) / 1e9 / c.sdot[t] if t in c.sdot else None


def comparisons(d: Data):
    """Per (model, test) with both engines: the ratio at each engine's best T and at every shared T."""
    out = {}
    for m in MODELS:
        for test in TESTS:
            p, q = best(d, [PINFER], m, test), best(d, LLAMA, m, test)
            if not p or not q:
                continue
            c = {"best": ratio(d, p, q, m, test)}
            for t in THREADS:
                a, b = best(d, [PINFER], m, test, [t]), best(d, LLAMA, m, test, [t])
                if a and b:
                    c[t] = ratio(d, a, b, m, test)
            out[(m, test)] = c
    return out


def attention_pct(rec: dict) -> float:
    """Attention's share of a profiled run's time, in %."""
    return 100 * sum(o["ticks"] for o in rec["ops"] if o["name"] == "attention") / rec["wall_ticks"]


def ceilings_ok(records) -> bool:
    """Both tools ran to their end: a pass cut off by the stop time does not count."""
    ok = {r["tool"] for r in records or [] if r["measure"].get("exit_code") == 0 and not r["measure"].get("stopped")}
    return ok == {"membw", "peakops"}


def validity(d: Data) -> dict:
    real = [r for r in d.runs if not r.get("warmup") and not (r.get("measure") or {}).get("stopped")]
    bad = [r for r in real if not r["verdict"]["valid"]]
    want = [(e, m, t, n) for e in (PINFER, *LLAMA) for m in MODELS for t in TESTS for n in planned(d, t)]
    short = [c for c in want if len(ts(d, *c)) < N_REQUIRED]
    temps = [r["thermal"]["temp_c_max"] for r in real if (r.get("thermal") or {}).get("temp_c_max") is not None]
    flags = defaultdict(int)
    for r in real:
        for f in r["verdict"].get("flags", []):
            flags[f] += 1
    # The worst campaign's share, so that a clean block cannot hide a bad one.
    share = {}
    for m in d.manifests:
        mine = [r for r in real if r.get("campaign", m["campaign"]) == m["campaign"]]
        share[m["campaign"]] = sum(not r["verdict"]["valid"] for r in mine) / len(mine) if mine else 0.0
    invalid = max(share.values(), default=0.0)
    no_ceil = [
        f"{m['campaign']} {s['session']} ({' and '.join(gone)})"
        for m in d.manifests for s in m.get("sessions", [])
        if (gone := [p for p in ("start", "end") if not ceilings_ok(s.get(f"ceilings_{p}"))])
    ]
    return {
        "attempts": len(real), "bad": bad, "invalid": invalid, "share": share, "no_ceil": no_ceil,
        "kernels": {s.get("kernel") for m in d.manifests for s in m.get("sessions", [])},
        "short": short, "want": len(want), "max_temp": max(temps, default=None), "flags": dict(flags),
        "complete": not short and not no_ceil and invalid <= INVALID_LIMIT and all(m.get("complete") for m in d.manifests),
    }


def facts(d: Data) -> dict[str, float | str]:
    f: dict[str, float | str] = {}
    for (e, m, test, t), c in d.cells.items():
        if not c["ts"]:
            continue
        k = f"{e}/{m}/{test}/T{t}"
        f[f"tok_s/{k}"] = med(c["ts"])
        if c["rss_kb"]:
            f[f"rss_mib/{k}"] = med(c["rss_kb"]) / 1024
        if (p := ceiling_pct(d, e, m, test, t)) is not None:
            f[f"ceiling_pct/{k}"] = p
    if d.fa:
        f |= fa_test.facts(d.fa)
    for x in d.fa_short:
        f |= fa_test.short_facts(x)
    if d.v4p:
        f |= v4_report.facts(d.v4p)
    if d.v4g:
        f |= v4_main.facts(d.v4g)
    f |= d.llama_prof
    for (m, test), by in comparisons(d).items():
        for at, r in by.items():
            k = f"{m}/{test}/{'best' if at == 'best' else f'T{at}'}"
            f |= {f"ratio/{k}": r["ratio"], f"ratio_lo/{k}": r["lo"], f"ratio_hi/{k}": r["hi"], f"words/{k}": r["words"]}
            if at == "best":
                rss = [med(d.cells[(e, m, test, t)]["rss_kb"] or [math.nan]) for e, t in (r["a"], r["b"])]
                f[f"rss_ratio/{k}"] = rss[0] / rss[1]
                for who, (e, t) in (("pinfer", r["a"]), ("llama", r["b"])):  # llama: its faster build
                    f[f"best_t/{who}/{m}/{test}"] = t
                    if (p := ceiling_pct(d, e, m, test, t)) is not None:
                        f[f"ceiling_pct/{who}/{m}/{test}/best"] = p
        if all(t in by for t in (1, 2, 3)):  # "with one to three threads each"
            low, *_, high = sorted((by[t] for t in (1, 2, 3)), key=lambda r: r["ratio"])
            said = {by[t]["words"] for t in (1, 2, 3)}
            f |= {f"ratio/{m}/{test}/T1-3/low": low["ratio"], f"ratio/{m}/{test}/T1-3/high": high["ratio"]}
            f |= dict.fromkeys((f"words/{m}/{test}/T1-3/low", f"words/{m}/{test}/T1-3/high"), said.pop() if len(said) == 1 else "mixed")
        if four := ts(d, PINFER, m, test, 4):  # what pinfer loses at T=4 against its best T, in %
            f[f"lost_at_4/{m}/{test}"] = 100 * (1 - med(four) / med(ts(d, PINFER, m, test, by["best"]["a"][1])))
    # The lowest and highest peak-memory ratio over the best-T comparisons. Apart for the long prompt: block D showed that
    # the two engines' order is the other way round there, so one range over both would hide it.
    for part, in_part in (("short", lambda k: "@d" not in k), ("long", lambda k: "@d" in k)):
        if rss := [v for k, v in f.items() if k.startswith("rss_ratio/qwen") and in_part(k)]:
            for end, v in (("min", min(rss)), ("max", max(rss))):
                f[f"rss_ratio/{part}/{end}"] = v
                f[f"rss_words/{part}/{end}"] = "equal" if abs(v - 1) < 0.005 else "more" if v > 1 else "less"
    # How much longer one generated token takes after the 2048-token prompt than without it, in ms; llama: its faster build.
    for m in MODELS:
        for t in THREADS:
            for who, engines in (("pinfer", [PINFER]), ("llama", LLAMA)):
                cold, deep_ = (best(d, engines, m, x, [t]) for x in ("tg128", "tg128@d2048"))
                if cold and deep_:
                    f[f"extra_ms/{who}/{m}/T{t}"] = 1000 / med(ts(d, deep_[0], m, "tg128@d2048", t)) - 1000 / med(ts(d, cold[0], m, "tg128", t))
    for who in ("pinfer", "llama"):  # over all four models, once every one has both tests
        for t in THREADS:
            if len(x := [f[k] for m in MODELS if (k := f"extra_ms/{who}/{m}/T{t}") in f]) == len(MODELS):
                f |= {f"extra_ms/{who}/all/T{t}/min": min(x), f"extra_ms/{who}/all/T{t}/max": max(x)}
    for c, x in d.ceil.items():
        f |= {f"membw_read/{c}/T{t}": v for t, v in x.membw.items()} | {f"sdot/{c}/T{t}": v for t, v in x.sdot.items()}
    # The 1.7B block's ceilings under a name that does not change with the campaign.
    if (c := d.source.get((PINFER, MODELS[3], "tg128", 1))) in d.ceil:
        x = d.ceil[c]
        f |= {f"membw_read/1.7b/T{t}": v for t, v in x.membw.items()} | {f"sdot/1.7b/T{t}": v for t, v in x.sdot.items()}
        kv = read_bytes(MODELS[3], "tg128@d2048") - read_bytes(MODELS[3], "tg128")  # the same for every model
        f |= {f"kv_read_ms/T{t}": kv / v / 1e6 for t, v in x.membw.items()}  # ms per token at the write-up's memory speed
    # Attention's share of the time at pinfer's best T, in %; per model size, the mean of the two formats.
    for test in TESTS:
        for size in ("0.6b", "1.7b"):
            got = [attention_pct(rec) for m, rec in d.profs
                   if size in m and (test, rec["n_threads"]) == (rec["test"], f.get(f"best_t/pinfer/{m}/{test}"))]
            if got:
                f[f"attention_pct/{size}/{test}"] = sum(got) / len(got)
    # pinfer's lead if llama.cpp cut 16 pieces per thread: rough, because the speeds come from different sessions.
    if d.pieces:
        m = llama_pieces.Q8
        f |= d.pieces
        top = max(d.pieces[f"pieces_tok_s/{m}/16/T{t}"] for t in llama_pieces.THREADS)
        if mine := best(d, [PINFER], m, "pp512"):
            f["pieces_lead/table"] = med(ts(d, mine[0], m, "pp512", mine[1])) / top
        if d.v4p and m in d.v4p["cells"]:
            f["pieces_lead/main"] = math.prod(d.v4p["cells"][m]["ts"]["new"]) ** 0.5 / top
    v = validity(d)
    f |= {"gemm_nc": nc(d)}
    f |= {"attempts": v["attempts"], "invalid_pct": 100 * v["invalid"], "max_temp_c": v["max_temp"]}
    return f


# ---- rendering ----


def name(model: str) -> tuple[str, str]:
    size, quant = re.fullmatch(r"qwen3-([\d.]+)b-(\w+)", model).groups()
    return f"Qwen3-{size}B", quant.upper()


def r_cell(r: dict | None) -> str:
    return "–" if r is None else f"{r['ratio']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]"


def pct(x: float | None) -> str:
    return "–" if x is None else f"{x:.0f} %"


def n_range(d: Data) -> str:
    n = {len(c["ts"]) for c in d.cells.values() if c["ts"]}
    return f"{min(n)}" if len(n) == 1 else f"{min(n)}–{max(n)}"


def engine(d: Data) -> str:
    """The commit of pinfer that was measured, only if the frozen spec of every campaign names it."""
    if not (c := d.cfg.get("engine")):
        return ""
    if wrong := [m["campaign"] for m in d.manifests if c not in m.get("spec_text", "")]:
        raise SystemExit(f"claims.toml names engine commit {c}, but the specs of {', '.join(wrong)} do not")
    return f" of pinfer's engine commit {c}"


def banner(d: Data) -> str:
    v = validity(d)
    names = ", ".join(f"`{m['campaign']}` ({'complete' if m.get('complete') else 'not complete'})" for m in d.manifests)
    gone = "; ".join(f"{test} at T={', '.join(map(str, left))}" for test in TESTS if (left := sorted(set(THREADS) - set(planned(d, test)))))
    gone = f" Not measured: {gone}. {d.cfg['not_planned']}" if gone else ""
    have = {test for (_, _, test, _), c in d.cells.items() if c["ts"]}
    if todo := [f"{test} at T={', '.join(map(str, planned(d, test)))}" for test in TESTS if test not in have]:
        gone = f" Still to be measured: {'; '.join(todo)}.{gone}"
    if v["complete"]:
        return (
            f"Results campaign {d.cfg.get('version', 'v1')}{engine(d)}: {names}, N = {n_range(d)} valid runs per cell, "
            f"at most {v['invalid']:.1%} of a block's attempts invalid.{gone}"
        )
    return (
        f"**Part of the planned matrix only.** From {names}, N = {n_range(d)} valid runs per cell; "
        f"{v['want'] - len(v['short'])} of the {v['want']} cells of the planned matrix have N ≥ {N_REQUIRED}.{gone}"
    )


def main_engine(d: Data) -> bool:
    """Does the README's table show the engine on main? Only if campaign v4g is valid (METHOD.md §13)."""
    return bool(d.v4g and not d.v4g["problems"])


def readme_table(d: Data) -> str:
    if main_engine(d):
        return "\n".join([BEGIN, "", *v4_main.readme_table(d.v4g, d.v4p, name), "", END])
    L = [
        BEGIN, "", banner(d), "",
        "| Model | Quant | Test | pinfer tok/s (T) | llama.cpp tok/s (build, T) | Ratio, each at its best T [95 % CI] "
        "| Ratio at T=4 [95 % CI] | % of ceiling, pinfer / llama.cpp | Peak RSS MiB, pinfer / llama.cpp |",
        "|" + "---|" * 9,
    ]
    for (m, test), by in comparisons(d).items():
        r = by["best"]
        (pe, pt), (le, lt) = r["a"], r["b"]
        rss = [med(d.cells[(e, m, test, t)]["rss_kb"]) / 1024 for e, t in (r["a"], r["b"])]
        L.append(
            f"| {name(m)[0]} | {name(m)[1]} | {test} | {med(ts(d, pe, m, test, pt)):.2f} ({pt}) "
            f"| {med(ts(d, le, m, test, lt)):.2f} ({le.removeprefix('llama-')}, {lt}) | {r_cell(r)} | {r_cell(by.get(4))} "
            f"| {pct(ceiling_pct(d, pe, m, test, pt))} / {pct(ceiling_pct(d, le, m, test, lt))} | {rss[0]:.0f} / {rss[1]:.0f} |"
        )
    L += [
        "",
        "Medians. The ratio is pinfer / the faster llama.cpp b13385 build (OpenMP `default` or `pthread`). The ceiling is "
        "measured memory read bandwidth for tg and the measured SDOT peak for pp, at the same thread count. "
        + ("tg128@d2048 generates after a 2048-token prompt; its share counts the KV cache that it reads as well. " if deep(d) else "") +
        (fa_test.note(d.fa, MODELS, name) + fa_test.short_note(d.fa_short, MODELS, name) if d.fa else "") +
        "Every cell: [docs/RESULTS.md](docs/RESULTS.md). Method: [docs/METHOD.md](docs/METHOD.md).",
        *(["", v4_report.note(d.v4p, MODELS, name, v4_main.again(d.v4g))] if d.v4p else []),
        "", END,
    ]
    return "\n".join(L)


GENERATED = "Generated by `harness/report.py` from `data/raw/`. Do not edit by hand."


def results_md(d: Data) -> str:
    v = validity(d)
    L = ["# Results", "", GENERATED, "", banner(d), ""]
    if main_engine(d):
        L += [f"**The README's table shows the engine on `main` ({v4_report.WITH}), which is newer.** Its results are in the two sections "
              f"\"The engine on main\" further down. Everything else here is the full campaign of the engine before it, {v4_report.BEFORE}.", ""]
    L += ["## Validity", ""]
    for m in d.manifests:
        ss = m.get("sessions", [])
        boots = len({s.get("boot_id") for s in ss})
        L.append(
            f"- `{m['campaign']}`: spec commit `{(m.get('spec_git') or 'none')[:12]}`, {len(ss)} session(s), "
            f"{m.get('valid_runs', '?')} of {m.get('planned_runs', '?')} planned runs valid, "
            f"{v['share'][m['campaign']]:.1%} of attempts invalid (limit {INVALID_LIMIT:.0%}), "
            + ("one boot." if boots == 1 else f"**{boots} boots: the sessions span a reboot**.")
        )
    L += [
        f"- Attempts {v['attempts']}, invalid {len(v['bad'])}. Kernel {', '.join(sorted(map(str, v['kernels'])))}.",
        f"- Hottest run {v['max_temp']:.1f} °C (gate 75 °C)." if v["max_temp"] is not None else "- No temperature data.",
        f"- Flags: {', '.join(f'{k} ({n})' for k, n in sorted(v['flags'].items())) or 'none'}.",
        f"- Cells with N ≥ {N_REQUIRED}: {v['want'] - len(v['short'])} of {v['want']}.",
    ]
    L += [f"- **Ceilings missing:** {x}; its drift is unknown." for x in v["no_ceil"]]
    L += [f"- **Ceiling drift over 3 %:** {x}" for x in d.drift] or ["- Ceilings: no drift over 3 % in the sessions that have both."]
    reasons = defaultdict(int)
    for r in v["bad"]:
        for x in r["verdict"]["reasons"]:
            reasons[x.split(":")[0]] += 1
    if reasons:
        L.append("- Invalid because of: " + ", ".join(f"{k} ({n})" for k, n in sorted(reasons.items())) + ".")
    L += ["", "## Every cell", "", f"Median [Q1–Q3] tok/s (n). Ratio: pinfer / the faster llama.cpp build at the same T, "
          f"ratio of medians with a bootstrap 95 % CI ({BOOTSTRAP:,} resamples). Best T is chosen from the same data, "
          "which its CI does not include.", ""]
    cmp = comparisons(d)
    for m in MODELS:
        for test in TESTS:
            rows = []
            for t in THREADS:
                got = {e: ts(d, e, m, test, t) for e in (PINFER, *LLAMA)}
                if not any(got.values()):
                    continue
                cols = []
                for e in (PINFER, *LLAMA):
                    if got[e]:
                        q1, q2, q3 = quartiles(got[e])
                        cols.append(f"{q2:.2f} [{q1:.2f}–{q3:.2f}] ({len(got[e])})")
                    else:
                        cols.append("–")
                r = cmp.get((m, test), {}).get(t)
                rows.append(f"| {t} | " + " | ".join(cols) + f" | {r_cell(r)} | {r['words'] if r else '–'} "
                            f"| {pct(ceiling_pct(d, PINFER, m, test, t))} |")
            if not rows:
                continue
            L += [f"### {' '.join(name(m))}, {test}", "",
                  "| T | pinfer | llama.cpp (OpenMP) | llama.cpp (pthread) | ratio [95 % CI] | claim | pinfer % of ceiling |",
                  "|" + "---|" * 7, *rows, ""]
            if (m, test) in cmp:
                b = cmp[(m, test)]["best"]
                L += [f"Each at its best T: {b['a'][0]} T={b['a'][1]} / {b['b'][0]} T={b['b'][1]} = {r_cell(b)}, {b['words']}.", ""]
    if d.before:
        names = ", ".join(f"`{m['campaign']}`" for m in d.before.manifests)
        L += ["## Before the last pinfer change", "", f"Median tok/s, {names} (an older pinfer build) → this campaign. The two ran on "
              "different days, so no ratio is taken between them (METHOD.md §10 and §11). llama.cpp's binaries did not change: the "
              "difference in its columns is a difference between the days.", "",
              "| Model | Test | T | pinfer | llama.cpp (OpenMP) | llama.cpp (pthread) |", "|" + "---|" * 6]
        for m in MODELS:
            for test in TESTS:
                for t in THREADS:
                    cols = [(ts(d.before, e, m, test, t), ts(d, e, m, test, t)) for e in (PINFER, *LLAMA)]
                    if all(cols[0]):
                        L.append(f"| {' '.join(name(m))} | {test} | {t} | "
                                 + " | ".join(f"{med(a):.2f} → {med(b):.2f}" if a and b else "–" for a, b in cols) + " |")
        L.append("")
    if d.fa:
        L += fa_test.section(d.fa, MODELS, name)
    for x in d.fa_short:
        L += fa_test.short_section(x, MODELS, name)
    if d.v4p:
        L += v4_report.section(d.v4p, MODELS, name, v4_main.ALSO if d.v4g else v4_report.AGAIN)
    if d.v4g:
        L += v4_main.section(d.v4g, MODELS, name)
    if d.loads:
        L += ["## Load time", "", "Process start to the end of a one-token prompt, T=4, no warm-up; median ms (n). Cold: the file's "
              "pages were dropped from the page cache first.", "", "| model | cache | pinfer | llama.cpp (OpenMP) |", "|---|---|---|---|"]
        g = defaultdict(list)
        for x in d.loads:
            if x["rc"] == 0:
                g[(x["model"], x["cache"], x["engine"])].append(x["wall_ms"])
        for m in MODELS:
            for c in ("warm", "cold"):
                cols = [f"{med(v):.0f} ({len(v)})" if (v := g.get((m, c, e))) else "–" for e in (PINFER, "llama-default")]
                L.append(f"| {' '.join(name(m))} | {c} | " + " | ".join(cols) + " |")
        L.append("")
    return "\n".join(L)


def points(d: Data) -> list[dict]:
    """Roofline points at each engine's best T. x = matrix ops per byte read, y = GOP/s."""
    out, block = [], nc(d)
    for (m, test), by in comparisons(d).items():
        for e, t in (by["best"]["a"], by["best"]["b"]):
            per_byte = 2 * 32 / (34 if m.endswith("q8_0") else 18)
            pp = test.startswith("pp")
            # Decode reads every weight once per token, and a filled KV cache. Prefill's GEMM reads the weights
            # about once per NC tokens in pinfer; llama.cpp's number is not known and is drawn at the same x.
            w = layer_weights(m) + (0 if pp else head_weights(m))
            reuse = block if pp else STREAMED[m] / read_bytes(m, test)
            out.append({"x": per_byte * reuse, "y": med(ts(d, e, m, test, t)) * 2 * w / 1e9,
                        "engine": e, "t": t, "label": f"{' '.join(name(m))} {test}", "guess": pp and e != PINFER})
    return out


def svg(d: Data) -> str:
    ceil = d.ceil[d.manifests[0]["campaign"]]  # the lines are the first campaign's; the table has them all
    W, H, x0, y0, x1, y1 = 760, 470, 70, 30, 560, 410
    lx, ly = (math.log10(0.5), math.log10(1000)), (0.0, 3.0)
    X = lambda v: x0 + (math.log10(v) - lx[0]) / (lx[1] - lx[0]) * (x1 - x0)  # noqa: E731
    Y = lambda v: y1 - (math.log10(v) - ly[0]) / (ly[1] - ly[0]) * (y1 - y0)  # noqa: E731
    S = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="sans-serif" font-size="11">',
        f'<rect width="{W}" height="{H}" fill="#fff"/>',
    ]
    for v in (1, 10, 100, 1000):
        S.append(f'<line x1="{x0}" x2="{x1}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#ddd"/>'
                 f'<text x="{x0 - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{v}</text>'
                 f'<line y1="{y0}" y2="{y1}" x1="{X(v):.1f}" x2="{X(v):.1f}" stroke="#ddd"/>'
                 f'<text x="{X(v):.1f}" y="{y1 + 16}" text-anchor="{"end" if v == 1000 else "middle"}">{v}</text>')
    S.append(f'<text x="{(x0 + x1) / 2}" y="{y1 + 34}" text-anchor="middle">matrix operations per byte read</text>'
             f'<text transform="translate(20 {(y0 + y1) / 2}) rotate(-90)" text-anchor="middle">GOP/s</text>')
    for t, colour in ((1, "#999"), (4, "#333")):
        if t not in ceil.sdot:
            continue
        for size, bw in sorted(ceil.levels.get(t, {}).items()):
            dram = size == max(ceil.levels[t])
            knee = ceil.sdot[t] / bw
            a = 10 ** lx[0]
            S.append(f'<polyline fill="none" stroke="{colour}" stroke-width="{2 if dram else 0.8}"'
                     f'{"" if dram else " stroke-dasharray=" + chr(34) + "3 3" + chr(34)} points="{X(a):.1f},{Y(a * bw):.1f} '
                     f'{X(max(knee, a)):.1f},{Y(min(ceil.sdot[t], max(knee, a) * bw)):.1f} {x1},{Y(ceil.sdot[t]):.1f}">'
                     f"<title>T={t}, read at {fmt_size(size)}: {bw:.1f} GB/s</title></polyline>")
        S.append(f'<text x="{x1 + 6}" y="{Y(ceil.sdot[t]) + 4:.1f}">T={t}: SDOT {ceil.sdot[t]:.0f} GOP/s</text>')
    pts = points(d)
    top = Y(ceil.sdot[1]) + 20  # below the T=1 label; up to 24 rows
    step = min(13, (H - 8 - top) / max(len(pts), 1))
    for i, p in enumerate(pts):
        cx, cy = X(p["x"]), Y(p["y"])
        c = "#257de0" if p["engine"] == PINFER else "#f47230"
        fill = "#fff" if p["guess"] else c
        S.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="{fill}" stroke="{c}" stroke-width="1.5">'
                 f"<title>{p['label']}, {p['engine']} T={p['t']}: {p['y']:.0f} GOP/s</title></circle>")
        S.append(f'<circle cx="{x1 + 12}" cy="{top + step * i - 3:.1f}" r="3.5" fill="{fill}" stroke="{c}" stroke-width="1.5"/>'
                 f'<text x="{x1 + 20}" y="{top + step * i:.1f}" font-size="9">{p["label"].removeprefix("Qwen3-")}, T={p["t"]}: {p["y"]:.0f}</text>')
    S.append(f'<circle cx="{x0 + 14}" cy="{y0 + 12}" r="4.5" fill="#257de0"/><text x="{x0 + 24}" y="{y0 + 16}">pinfer</text>'
             f'<circle cx="{x0 + 74}" cy="{y0 + 12}" r="4.5" fill="#f47230"/><text x="{x0 + 84}" y="{y0 + 16}">llama.cpp '
             "(hollow: x not known)</text></svg>")
    return "\n".join(S) + "\n"


def op_lines(model: str, rec: dict, membw: dict[int, float], peak: float | None) -> list[str]:
    """m6_roofline's per-op table with the model named; for a prompt, the unit is the call, not the token."""
    lines, cov = op_table(rec, membw, peak)
    title = f"### {' '.join(name(model))}, "
    if not rec["test"].startswith("pp"):
        return [lines[0].replace("### ", title, 1), *lines[1:]]
    ms = 1e3 * rec["wall_ticks"] / rec["hz"] / rec["tokens"]
    head = f"{title}{rec['test']}, T={rec['n_threads']}, fuse `{rec['fuse']}`: {ms:.0f} ms/call; coverage {100 * cov:.1f} %"
    return [head, *(x.replace("% of token", "% of call").replace("/token", "/call").replace("of the token", "of the call") for x in lines[1:])]


def roofline_md(d: Data) -> str:
    L = ["# Roofline", "", GENERATED, "", banner(d), "", "![Roofline](roofline.svg)", "",
         "Solid lines: the measured DRAM read bandwidth and SDOT peak at T=1 (grey) and T=4 (black); dashed lines: read bandwidth "
         "from the caches, where the campaign measured it. Points: each engine at its best T.", "",
         "- **Decode** (tg) reads every weight once per token, so its ceiling is read bandwidth: tok/s × weight bytes per token "
         "(the file less the embedding table) / `membw` read at the same T."
         + (" After a 2048-token prompt it also reads the KV cache, about 242 MB per token; those bytes are counted too." if deep(d) else ""),
         "- **Prefill** (pp) reuses the weights across tokens, so its ceiling is compute: tok/s × 2 operations per layer weight / "
         "`peakops` SDOT at the same T. Attention and everything else that is not a weight matrix is not counted as work, "
         "so 100 % is out of reach.",
         f"- Prefill's x position is derived from pinfer's blocking (a weight is read about once per {nc(d)} tokens), not measured.", "",
         "## Ceilings", "", "| Campaign | T | read, GB/s | SDOT, GOP/s |", "|---|---|---|---|"]
    L += [f"| {n} | {t} | {c.membw[t]:.2f} | {c.sdot[t]:.1f} |" for n, c in d.ceil.items() for t in THREADS if t in c.membw and t in c.sdot]
    L += ["", "Medians of each campaign's session start and end measurements. The figure's lines are the first campaign's.", "", "## Share of the ceiling", "",
          "| Model | Test | T | pinfer | llama.cpp (OpenMP) | llama.cpp (pthread) |", "|---|---|---|---|---|---|"]
    for m in MODELS:
        for test in TESTS:
            for t in THREADS:
                p = [ceiling_pct(d, e, m, test, t) for e in (PINFER, *LLAMA)]
                if any(x is not None for x in p):
                    L.append(f"| {' '.join(name(m))} | {test} | {t} | " + " | ".join(map(pct, p)) + " |")
    if d.profs:
        L += ["", "## Where pinfer's time goes", "",
              "Per-op timers of the `prof` build (source: " + ", ".join(f"`{p}`" for p in d.cfg["prof_logs"]) + "). A pp table "
              "is per call, that is per prompt, and counts each weight's bytes once although the GEMM reads them again for every "
              f"{nc(d)} tokens, so its GB/s are too low by that factor.", "",
              "\"% peak\" is the share of the SDOT peak and \"bound\" the nearer of the two ceilings. Both are given for the matrix "
              "products only. Attention and the small steps are f32 and f16 work, so SDOT is not their limit. Their data is mostly "
              "in the caches, so \"% membw\", a share of DRAM bandwidth, can pass 100 there and does not mean they wait for DRAM.", ""]
        if d.cfg.get("prof_note"):
            L += [d.cfg["prof_note"], ""]
        c = d.ceil[d.manifests[0]["campaign"]]
        for m, rec in d.profs:
            L += op_lines(m, rec, c.membw, c.sdot.get(1))
    return "\n".join(L).rstrip() + "\n"


def repro_cells(d: Data) -> str:
    """What harness/repro.py needs to repeat a cell: each engine at its best T, as in the README table."""
    out = {}
    for (m, test), by in comparisons(d).items():
        r = by["best"]
        (e, t), (q, u) = r["a"], r["b"]
        if (camp := d.source[e, m, test, t]) != d.source[q, m, test, u]:
            raise ValueError(f"{m} {test}: the two engines come from different campaigns")
        out[f"{m}/{test}"] = {
            "campaign": camp, "pinfer_t": t, "llama": q, "llama_t": u,
            "pinfer_tok_s": round(med(ts(d, e, m, test, t)), 3), "llama_tok_s": round(med(ts(d, q, m, test, u)), 3),
            **{k: round(r[k], 4) for k in ("ratio", "lo", "hi")},
        }
    return json.dumps(out, indent=1) + "\n"


def outputs(d: Data, root: Path = ROOT) -> dict[Path, str]:
    readme = (root / "README.md").read_text(encoding="utf-8")
    if readme.count(BEGIN) != 1 or readme.count(END) != 1:
        raise ValueError("README.md needs exactly one results:begin and one results:end marker")
    import figures  # here, because it imports this module

    head, rest = readme.split(BEGIN)
    return figures.figures(d, root) | {
        root / "README.md": head + readme_table(d) + rest.split(END)[1],
        root / "docs" / "RESULTS.md": results_md(d),
        root / "docs" / "ROOFLINE.md": roofline_md(d),
        root / "docs" / "roofline.svg": svg(d),
        root / "docs" / "repro-cells.json": repro_cells(d),
    }


def stale(d: Data, root: Path = ROOT) -> list[str]:
    return [
        str(p.relative_to(root)).replace("\\", "/")
        for p, text in outputs(d, root).items()
        if not p.exists() or p.read_text(encoding="utf-8") != text
    ]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--root", type=Path, default=ROOT)
    a = ap.parse_args(argv)
    d = gather(a.root)
    if a.check:
        old = stale(d, a.root)
        for p in old:
            print(f"STALE {p}: not what the raw data gives; run harness/report.py")
        return 1 if old else 0
    for p, text in outputs(d, a.root).items():
        p.write_text(text, encoding="utf-8", newline="\n")
        print(p.relative_to(a.root))
    return 0


if __name__ == "__main__":
    sys.exit(main())
