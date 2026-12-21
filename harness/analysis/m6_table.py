"""M6 tables: decode against llama.cpp, the fusion A/B, the Q8_0 regression check (PLAN.md §6, W8).

    uv run python analysis/m6_table.py decode RAW --model qwen3-1.7b-q4_0 --pinfer pinfer pinfer-greedy
    uv run python analysis/m6_table.py fusion RAW --model qwen3-1.7b-q4_0 --base fuse-none
    uv run python analysis/m6_table.py q8 RAW --model qwen3-1.7b-q8_0 --pinfer pinfer-q8 --m5-raw ../data/raw/m5-decode

Each reads `manifest.json`, `runs.jsonl` and `ceilings/*.jsonl` of one campaign
and writes `m6-<mode>-<model>.csv` and `.md` to `--out`. The cell rules, the
bootstrap (10,000 resamples, fixed seed) and the claim words are
baseline_table.py's: valid runs only; a ratio of medians is "faster" or
"slower" only if its 95 % CI excludes 1.0 and the ratio is at least 3 % away
from it, "parity" if the CI lies within [0.97, 1.03], otherwise "no
detectable difference".

`decode` exits 1 when the best pinfer engine at its best thread count is below
`--target` times the best llama.cpp build at its best thread count (the
M6 done test, 0.8 by default). `q8` compares each M6 engine with M5's same
build (`--m5-engine`, default pinfer-musl) at the same T and exits 1 if T=1 is
"slower" by the claim rule.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from baseline_table import (  # noqa: E402
    BOOTSTRAP,
    boot_ratio,
    cells,
    ceilings_summary,
    claim_words,
    load,
    quartiles,
)

SEED = 20270205
TEST = "tg128"
LLAMA = ("llama-default", "llama-pthread")
# Bytes streamed per token = the file less token_embd (a one-row lookup; both
# Qwen3 GGUFs here carry a separate output.weight).
STREAMED = {
    "qwen3-1.7b-q4_0": 1_149_237_376 - 151_936 * 2048 // 32 * 18,
    "qwen3-0.6b-q4_0": 428_976_256 - 151_936 * 1024 // 32 * 18,
    "qwen3-1.7b-q8_0": 2_165_045_376 - 151_936 * 2048 // 32 * 34,
    "qwen3-0.6b-q8_0": 804_759_680 - 151_936 * 1024 // 32 * 34,
}


def membw_read(ceil: list[dict]) -> dict[int, float]:
    """Median over the session's membw read records at the largest size, by T."""
    membw, _ = ceilings_summary(ceil)
    sizes = {k[2] for k in membw if k[0] == "read"}
    if not sizes:
        return {}
    big = max(sizes)
    return {k[1]: float(np.median(v)) for k, v in membw.items() if k[0] == "read" and k[2] == big}


def cell_rows(cs: dict, model: str, engines: list[str], streamed: int | None) -> list[dict]:
    threads = sorted({k[3] for k in cs})
    rows = []
    for e in engines:
        for t in threads:
            c = cs.get((e, model, TEST, t))
            if not c or not c["ts"]:
                continue
            q1, med, q3 = quartiles(c["ts"])
            rows.append(
                {
                    "engine": e,
                    "threads": t,
                    "n_valid": len(c["ts"]),
                    "median_ts": med,
                    "q1_ts": q1,
                    "q3_ts": q3,
                    "streamed_gb_s": med * streamed / 1e9 if streamed else float("nan"),
                }
            )
    return rows


def best(cs: dict, model: str, engines: list[str]) -> tuple[str, int, float, list[float]] | None:
    pick = None
    for (e, m, test, t), c in cs.items():
        if e in engines and m == model and test == TEST and c["ts"]:
            med = float(np.median(c["ts"]))
            if pick is None or med > pick[2]:
                pick = (e, t, med, c["ts"])
    return pick


def write_csv(path: Path, rows: list[dict]) -> None:
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("engine", "threads"), k))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def table(rows: list[dict], membw: dict[int, float]) -> list[str]:
    L = [
        "| engine | T | n | median tok/s | IQR | streamed GB/s | % of membw read |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        mb = membw.get(r["threads"])
        g = r["streamed_gb_s"]
        pct = f"{100 * g / mb:.0f} %" if mb and g == g else "–"
        gs = f"{g:.2f}" if g == g else "–"
        L.append(
            f"| {r['engine']} | {r['threads']} | {r['n_valid']} | {r['median_ts']:.3f} "
            f"| {r['q1_ts']:.3f}–{r['q3_ts']:.3f} | {gs} | {pct} |"
        )
    return L


def decode(a: argparse.Namespace) -> int:
    manifest, runs, ceil = load(a.raw)
    cs = cells(runs)
    streamed = STREAMED.get(a.model)
    pinfer = a.pinfer
    rows = cell_rows(cs, a.model, [*LLAMA, *pinfer], streamed)
    membw = membw_read(ceil)
    rng = np.random.default_rng(SEED)
    for r in rows:
        if r["engine"] in pinfer:
            for peer in LLAMA:
                p = cs.get((peer, a.model, TEST, r["threads"]))
                c = cs[(r["engine"], a.model, TEST, r["threads"])]
                if p and p["ts"]:
                    lo, hi = boot_ratio(c["ts"], p["ts"], rng)
                    ratio = r["median_ts"] / float(np.median(p["ts"]))
                    r[f"vs_{peer}"] = ratio
                    r[f"vs_{peer}_lo"] = lo
                    r[f"vs_{peer}_hi"] = hi
                    r[f"vs_{peer}_words"] = claim_words(ratio, lo, hi, r["engine"])
    md = [
        f"# M6 decode: pinfer against llama.cpp, {a.model} {TEST}",
        "",
        f"Campaign `{manifest.get('campaign')}`, kind `{manifest.get('kind')}`; valid runs only, "
        f"median and IQR of tok/s. Bootstrap: {BOOTSTRAP:,} resamples, seed {SEED}.",
        "",
        *table(rows, membw),
    ]
    if streamed:
        md += ["", f"Streamed bytes per token: {streamed / 1e9:.3f} GB (file less token_embd)."]
    md += ["", "## pinfer against llama.cpp at the same T (ratio of medians, 95 % CI)", ""]
    md += ["| engine | T | " + " | ".join(LLAMA) + " |", "|---|---|" + "---|" * len(LLAMA)]
    for r in rows:
        if r["engine"] not in pinfer:
            continue
        cells_ = []
        for p in LLAMA:
            k = f"vs_{p}"
            cells_.append(f"{r[k]:.3f} [{r[k + '_lo']:.3f}, {r[k + '_hi']:.3f}] {r[k + '_words']}" if k in r else "–")
        md.append(f"| {r['engine']} | {r['threads']} | " + " | ".join(cells_) + " |")
    if membw:
        md += ["", "## membw read (GB/s, largest size, median)", ""]
        md += ["| T | GB/s |", "|---|---|"] + [f"| {t} | {v:.2f} |" for t, v in sorted(membw.items())]

    ok = True
    md += ["", f"## Done test: best pinfer / best llama.cpp, each at its best T (target {a.target})", ""]
    lb = best(cs, a.model, list(LLAMA))
    for e in pinfer:
        pb = best(cs, a.model, [e])
        if not pb or not lb:
            md.append(f"- {e}: no valid runs")
            continue
        lo, hi = boot_ratio(pb[3], lb[3], np.random.default_rng(SEED))
        ratio = pb[2] / lb[2]
        verdict = ratio >= a.target
        md.append(
            f"- {e} T={pb[1]} {pb[2]:.3f} tok/s over {lb[0]} T={lb[1]} {lb[2]:.3f} tok/s: ratio {ratio:.3f} "
            f"(95 % CI {lo:.3f}–{hi:.3f}) → **{'PASS' if verdict else 'FAIL'}**"
        )
        if e == pinfer[0]:
            ok = verdict
    md.append("")
    text = "\n".join(md)
    a.out.mkdir(parents=True, exist_ok=True)
    write_csv(a.out / f"m6-decode-{a.model}.csv", rows)
    (a.out / f"m6-decode-{a.model}.md").write_text(text, encoding="utf-8", newline="\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    return 0 if ok else 1


def fusion(a: argparse.Namespace) -> int:
    manifest, runs, _ = load(a.raw)
    cs = cells(runs)
    engines = sorted({k[0] for k in cs if k[1] == a.model and k[2] == TEST})
    threads = sorted({k[3] for k in cs if k[1] == a.model})
    rng = np.random.default_rng(SEED)
    rows = []
    for t in threads:
        base = cs.get((a.base, a.model, TEST, t))
        if not base or not base["ts"]:
            continue
        bmed = float(np.median(base["ts"]))
        for e in [a.base] + [x for x in engines if x != a.base]:
            c = cs.get((e, a.model, TEST, t))
            if not c or not c["ts"]:
                continue
            q1, med, q3 = quartiles(c["ts"])
            row = {"engine": e, "threads": t, "n_valid": len(c["ts"]), "median_ts": med, "q1_ts": q1, "q3_ts": q3}
            if e != a.base:
                lo, hi = boot_ratio(c["ts"], base["ts"], rng)
                row.update(ratio=med / bmed, ci_lo=lo, ci_hi=hi, words=claim_words(med / bmed, lo, hi, e))
            rows.append(row)
    md = [
        f"# M6 fusion A/B: {a.model} {TEST} (base `{a.base}`)",
        "",
        f"Campaign `{manifest.get('campaign')}`; interleaved runs, valid only. Ratio of medians against the base "
        f"with a {BOOTSTRAP:,}-resample bootstrap 95 % CI (seed {SEED}). A fusion that does not show "
        "'faster' stays off.",
        "",
        "| variant | T | n | median tok/s | IQR | ratio vs base | 95 % CI | verdict |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if "ratio" in r:
            tail = f"{r['ratio']:.3f} | [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] | {r['words']}"
        else:
            tail = "1 (base) | – | –"
        md.append(
            f"| {r['engine']} | {r['threads']} | {r['n_valid']} | {r['median_ts']:.3f} "
            f"| {r['q1_ts']:.3f}–{r['q3_ts']:.3f} | {tail} |"
        )
    md.append("")
    text = "\n".join(md)
    a.out.mkdir(parents=True, exist_ok=True)
    write_csv(a.out / f"m6-fusion-{a.model}.csv", rows)
    (a.out / f"m6-fusion-{a.model}.md").write_text(text, encoding="utf-8", newline="\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    return 0


def q8(a: argparse.Namespace) -> int:
    """Q8_0 decode must not regress: each M6 build against the same build in M5, at the same T."""
    manifest, runs, ceil = load(a.raw)
    cs = cells(runs)
    _, m5runs, _ = load(a.m5_raw)
    m5 = cells(m5runs)
    rows = cell_rows(cs, a.model, a.pinfer, STREAMED.get(a.model))
    membw = membw_read(ceil)
    md = [
        f"# M6 Q8_0 regression check: {a.model} {TEST}",
        "",
        f"Campaign `{manifest.get('campaign')}` against M5's `{a.m5_raw.name}`; valid runs only, median of tok/s. "
        f"Each M6 engine is compared with M5's `{a.m5_engine}` (the same build and libc) at the same T; "
        f"a regression is a ratio of medians whose 95 % CI is below 1.0 and at least 3 % down "
        f"({BOOTSTRAP:,} resamples, seed {SEED}). T=1 is the done-test gate.",
        "",
        *table(rows, membw),
        "",
        f"## Against M5's `{a.m5_engine}`, same T (ratio of medians, 95 % CI)",
        "",
        "| engine | T | M6 tok/s | M5 tok/s | ratio [95 % CI] | claim |",
        "|---|---|---|---|---|---|",
    ]
    ok = True
    gate = []
    for r in rows:
        t = r["threads"]
        c = cs[(r["engine"], a.model, TEST, t)]["ts"]
        base = m5.get((a.m5_engine, a.model, TEST, t))
        if not base or not base["ts"]:
            md.append(f"| {r['engine']} | {t} | {r['median_ts']:.3f} | – | – | no M5 runs at this T |")
            continue
        m5med = float(np.median(base["ts"]))
        ratio = r["median_ts"] / m5med
        lo, hi = boot_ratio(c, base["ts"], np.random.default_rng(SEED))
        words = claim_words(ratio, lo, hi, r["engine"])
        md.append(f"| {r['engine']} | {t} | {r['median_ts']:.3f} | {m5med:.3f} | {ratio:.3f} [{lo:.3f}, {hi:.3f}] | {words} |")
        if t == 1:
            regressed = words.endswith("slower")
            ok &= not regressed
            gate.append(
                f"- {r['engine']} T=1: {r['median_ts']:.3f} tok/s against M5 `{a.m5_engine}` {m5med:.3f} "
                f"(n={len(base['ts'])} valid runs): ratio {ratio:.3f}, 95 % CI {lo:.3f}–{hi:.3f}, {words} "
                f"→ **{'FAIL' if regressed else 'PASS'}**"
            )
    md += ["", "## Done test: no regression at T=1", "", *(gate or ["- no T=1 cells to compare"]), ""]
    info = []
    for e in ("pinfer-musl", "pinfer-gnu"):
        c = m5.get((e, a.model, TEST, 1))
        if c and c["ts"]:
            info.append(f"`{e}` {float(np.median(c['ts'])):.3f} tok/s ({len(c['ts'])} valid runs)")
    md.append(
        "For reference, M5's T=1 medians are " + ("; ".join(info) if info else "not in the M5 data")
        + ". The brief's 6.96 tok/s is the glibc (`pinfer-gnu`) one; the musl build is compared with M5's musl "
        "and a glibc build with M5's glibc, so no other pairing gives a verdict here."
    )
    md.append("")
    text = "\n".join(md)
    a.out.mkdir(parents=True, exist_ok=True)
    write_csv(a.out / f"m6-q8-{a.model}.csv", rows)
    (a.out / f"m6-q8-{a.model}.md").write_text(text, encoding="utf-8", newline="\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    for name in ("decode", "fusion", "q8"):
        p = sub.add_parser(name)
        p.add_argument("raw", type=Path)
        p.add_argument("--model", required=True)
        p.add_argument("--out", type=Path, default=None)
        if name == "fusion":
            p.add_argument("--base", default="fuse-none")
        else:
            p.add_argument("--pinfer", nargs="+", required=True)
        if name == "decode":
            p.add_argument("--target", type=float, default=0.8)
        if name == "q8":
            p.add_argument("--m5-raw", type=Path, required=True, help="M5's campaign directory (data/raw/m5-decode)")
            p.add_argument(
                "--m5-engine",
                default="pinfer-musl",
                help="M5's engine to compare with: the same build and libc as the M6 engines (default pinfer-musl)",
            )
    a = ap.parse_args(argv)
    if a.out is None:
        a.out = a.raw.parent.parent / "derived" / a.raw.name
    return {"decode": decode, "fusion": fusion, "q8": q8}[a.mode](a)


if __name__ == "__main__":
    raise SystemExit(main())
