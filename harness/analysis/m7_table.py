"""M7 tables: the prefill done test and the decode no-regression check (METHOD.md section 8).

    uv run python analysis/m7_table.py prefill data/raw/m7-prefill --model qwen3-1.7b-q8_0 --out data/derived/m7
    uv run python analysis/m7_table.py decode data/raw/m7-decode --model qwen3-1.7b-q4_0 \
        --m6-raw data/raw/m6-decode --m6-engine pinfer --out data/derived/m7

prefill: pp512 per engine and T (median, IQR), pinfer over each llama.cpp
build at the same T, then the done test: pinfer over the faster llama.cpp
build at T = 4 (pass at >= --target, default 0.6), and beside it pinfer at
its best T over llama.cpp at its best T. Exit status 1 if the T = 4 test fails.

decode: tg128 of the M7 binary over the same M6 engine at the same T. A
regression is a CI below 1.0 and >= 3 % down (METHOD.md section 7); exit
status 1 if any T regresses.

Ratios are ratios of medians with a bootstrap 95 % CI (baseline_table.py).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from baseline_table import BOOTSTRAP, boot_ratio, cells, claim_words, load, quartiles  # noqa: E402

SEED = 20270205
LLAMA = ("llama-default", "llama-pthread")
PINFER = "pinfer"


def rows_for(cs: dict, model: str, test: str, engines: list[str]) -> list[dict]:
    rows = []
    for e in engines:
        for t in sorted({k[3] for k in cs}):
            c = cs.get((e, model, test, t))
            if c and c["ts"]:
                q1, med, q3 = quartiles(c["ts"])
                rows.append({"engine": e, "threads": t, "n_valid": len(c["ts"]), "median_ts": med, "q1_ts": q1, "q3_ts": q3})
    return rows


def ratio(a: list[float], b: list[float]) -> tuple[float, float, float]:
    lo, hi = boot_ratio(a, b, np.random.default_rng(SEED))
    return float(np.median(a)) / float(np.median(b)), lo, hi


def best_cell(cs: dict, model: str, test: str, engines) -> tuple[str, int, list[float]] | None:
    pick = None
    for (e, m, te, t), c in cs.items():
        if e in engines and m == model and te == test and c["ts"]:
            if pick is None or np.median(c["ts"]) > np.median(pick[2]):
                pick = (e, t, c["ts"])
    return pick


def write(out: Path, stem: str, rows: list[dict], md: list[str]) -> str:
    out.mkdir(parents=True, exist_ok=True)
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with (out / f"{stem}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    text = "\n".join(md) + "\n"
    (out / f"{stem}.md").write_text(text, encoding="utf-8", newline="\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    return text


def prefill(a: argparse.Namespace) -> int:
    manifest, runs, _ = load(a.raw)
    cs = cells(runs)
    test = a.test
    rows = rows_for(cs, a.model, test, [*LLAMA, PINFER])
    md = [f"# M7 prefill: pinfer against llama.cpp, {a.model} {test}", "",
          f"Campaign `{manifest.get('campaign')}`; valid runs only, median and IQR of tok/s. "
          f"Bootstrap: {BOOTSTRAP:,} resamples, seed {SEED}.", "",
          "| engine | T | n | median tok/s | IQR |", "|---|---|---|---|---|"]
    md += [f"| {r['engine']} | {r['threads']} | {r['n_valid']} | {r['median_ts']:.2f} | {r['q1_ts']:.2f}–{r['q3_ts']:.2f} |" for r in rows]
    md += ["", "## pinfer over llama.cpp at the same T (ratio of medians, 95 % CI)", "",
           "| T | " + " | ".join(LLAMA) + " |", "|---|" + "---|" * len(LLAMA)]
    for r in rows:
        if r["engine"] != PINFER:
            continue
        mine = cs[(PINFER, a.model, test, r["threads"])]["ts"]
        parts = []
        for peer in LLAMA:
            p = cs.get((peer, a.model, test, r["threads"]))
            if p and p["ts"]:
                q, lo, hi = ratio(mine, p["ts"])
                r[f"vs_{peer}"], r[f"vs_{peer}_lo"], r[f"vs_{peer}_hi"] = q, lo, hi
                parts.append(f"{q:.3f} [{lo:.3f}, {hi:.3f}] {claim_words(q, lo, hi, PINFER)}")
            else:
                parts.append("–")
        md.append(f"| {r['threads']} | " + " | ".join(parts) + " |")

    ok = False
    md += ["", f"## Done test: pinfer over the faster llama.cpp build at T = 4 (target {a.target})", ""]
    mine = cs.get((PINFER, a.model, test, 4))
    peers = [(p, cs[(p, a.model, test, 4)]["ts"]) for p in LLAMA if cs.get((p, a.model, test, 4)) and cs[(p, a.model, test, 4)]["ts"]]
    if mine and mine["ts"] and peers:
        peer, pts = max(peers, key=lambda x: np.median(x[1]))
        q, lo, hi = ratio(mine["ts"], pts)
        ok = q >= a.target
        md.append(f"- pinfer T=4 {np.median(mine['ts']):.2f} tok/s over {peer} T=4 {np.median(pts):.2f} tok/s: "
                  f"ratio {q:.3f} (95 % CI {lo:.3f}–{hi:.3f}) → **{'PASS' if ok else 'FAIL'}**")
    else:
        md.append("- no valid runs at T = 4 → **FAIL**")
    pb, lb = best_cell(cs, a.model, test, [PINFER]), best_cell(cs, a.model, test, LLAMA)
    if pb and lb:
        q, lo, hi = ratio(pb[2], lb[2])
        md.append(f"- each at its best T: pinfer T={pb[1]} {np.median(pb[2]):.2f} over {lb[0]} T={lb[1]} "
                  f"{np.median(lb[2]):.2f}: ratio {q:.3f} (95 % CI {lo:.3f}–{hi:.3f}) "
                  f"({'≥' if q >= a.target else '<'} {a.target})")
    md.append("")
    write(a.out, f"m7-prefill-{a.model}", rows, md)
    return 0 if ok else 1


def decode(a: argparse.Namespace) -> int:
    manifest, runs, _ = load(a.raw)
    m6_manifest, m6_runs, _ = load(a.m6_raw)
    cs, c6 = cells(runs), cells(m6_runs)
    test = a.test
    md = [f"# M7 decode no-regression: {a.model} {test}, M7 `{PINFER}` over M6 `{a.m6_engine}`", "",
          f"Campaigns `{manifest.get('campaign')}` and `{m6_manifest.get('campaign')}`; valid runs only. "
          "A regression is a CI below 1.0 and ≥ 3 % down.", "",
          "| T | M7 median | M6 median | ratio | 95 % CI | verdict |", "|---|---|---|---|---|---|"]
    rows, ok = [], True
    for t in sorted({k[3] for k in cs}):
        m7, m6 = cs.get((PINFER, a.model, test, t)), c6.get((a.m6_engine, a.model, test, t))
        if not (m7 and m7["ts"] and m6 and m6["ts"]):
            continue
        q, lo, hi = ratio(m7["ts"], m6["ts"])
        bad = hi < 1.0 and q <= 0.97
        ok &= not bad
        verdict = "REGRESSION" if bad else ("faster" if lo > 1.0 and q >= 1.03 else "no regression")
        rows.append({"threads": t, "m7_median": float(np.median(m7["ts"])), "m6_median": float(np.median(m6["ts"])),
                     "ratio": q, "lo": lo, "hi": hi, "verdict": verdict})
        md.append(f"| {t} | {rows[-1]['m7_median']:.3f} | {rows[-1]['m6_median']:.3f} | {q:.3f} | {lo:.3f}–{hi:.3f} | {verdict} |")
    if not rows:
        md.append("| – | no common cells | | | | FAIL |")
        ok = False
    md.append("")
    write(a.out, f"m7-decode-{a.model}", rows, md)
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn, test in (("prefill", prefill, "pp512"), ("decode", decode, "tg128")):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("raw", type=Path)
        p.add_argument("--model", required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--test", default=test)
        if name == "prefill":
            p.add_argument("--target", type=float, default=0.6)
        else:
            p.add_argument("--m6-raw", type=Path, required=True)
            p.add_argument("--m6-engine", required=True, help="pinfer (m6-decode, Q4_0) or pinfer-q8 (m6-q8, Q8_0)")
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
