"""M5 decode table: pinfer against llama.cpp on Qwen3-1.7B Q8_0 tg128 (PLAN.md §6, W7).

    uv run python analysis/m5_table.py ../data/raw/m5-decode [--kernels ../data/raw/m5-kernels/m5-kernels.log]
                                       [--out ../data/derived/m5-decode]

Reads `manifest.json`, `runs.jsonl` and `ceilings/*.jsonl` of the m5-decode
campaign and, optionally, the `pinfer gemv` lines of the kernel check, and
writes `m5-decode.csv` and `m5-decode.md`. Nothing else goes in. The cell
rules and the bootstrap are baseline_table.py's (valid runs only, median and
IQR, 10,000 resamples with a fixed seed).

Done test (interim): the best-thread-count median of pinfer-musl, the usual
binary, over the best median of any llama.cpp build at any thread count must
be at least 0.7.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from baseline_table import (  # noqa: E402
    BOOTSTRAP,
    boot_ratio,
    cells,
    claim_words,
    load,
    quartiles,
    ceilings_summary,
)

SEED = 20270129
MODEL = "qwen3-1.7b-q8_0"
TEST = "tg128"
TARGET = 0.7
PINFER = "pinfer-musl"
LLAMA = ("llama-default", "llama-pthread")
# Weight bytes read per decoded token: the file less token_embd, which is
# untied in Qwen3-1.7B and only one row of it is touched. 151936 x 2048 Q8_0
# elements, 34 bytes per 32.
FILE_BYTES = 2_165_045_376
EMBD_BYTES = 151_936 * 2048 // 32 * 34
STREAMED = FILE_BYTES - EMBD_BYTES


def gemv_lines(path: Path) -> dict[int, float]:
    out: dict[int, float] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("{") and '"pinfer gemv"' in line:
            r = json.loads(line)
            out[int(r["n_threads"])] = float(r["avg_gb_s"])
    return out


def membw_read(ceil: list[dict]) -> dict[int, float]:
    """Median over the session's membw read records at the largest size, by T."""
    membw, _ = ceilings_summary(ceil)
    sizes = {k[2] for k in membw if k[0] == "read"}
    if not sizes:
        return {}
    big = max(sizes)
    return {k[1]: float(np.median(v)) for k, v in membw.items() if k[0] == "read" and k[2] == big}


def build_rows(cs: dict) -> list[dict]:
    rng = np.random.default_rng(SEED)
    engines = sorted({k[0] for k in cs if k[1] == MODEL and k[2] == TEST})
    threads = sorted({k[3] for k in cs})
    rows = []
    for e in engines:
        for t in threads:
            c = cs.get((e, MODEL, TEST, t))
            if not c or not c["ts"]:
                continue
            q1, med, q3 = quartiles(c["ts"])
            row = {
                "engine": e,
                "threads": t,
                "n_valid": len(c["ts"]),
                "attempts": c["attempts"],
                "median_ts": med,
                "q1_ts": q1,
                "q3_ts": q3,
                "streamed_gb_s": med * STREAMED / 1e9,
            }
            if e == PINFER:
                for peer in LLAMA + ("pinfer-gnu",):
                    p = cs.get((peer, MODEL, TEST, t))
                    if p and p["ts"]:
                        lo, hi = boot_ratio(c["ts"], p["ts"], rng)
                        r = med / float(np.median(p["ts"]))
                        row[f"vs_{peer}"] = r
                        row[f"vs_{peer}_lo"] = lo
                        row[f"vs_{peer}_hi"] = hi
                        row[f"vs_{peer}_words"] = claim_words(r, lo, hi, e)
            rows.append(row)
    return rows


def best(cs: dict, engines: tuple[str, ...]) -> tuple[str, int, float, list[float]]:
    pick = None
    for (e, m, test, t), c in cs.items():
        if e in engines and m == MODEL and test == TEST and c["ts"]:
            med = float(np.median(c["ts"]))
            if pick is None or med > pick[2]:
                pick = (e, t, med, c["ts"])
    if pick is None:
        raise SystemExit(f"no valid {TEST} runs for {engines}")
    return pick


def done_test(cs: dict) -> dict:
    pe, pt, pmed, pts = best(cs, (PINFER,))
    le, lt, lmed, lts = best(cs, LLAMA)
    rng = np.random.default_rng(SEED)
    lo, hi = boot_ratio(pts, lts, rng)
    ratio = pmed / lmed
    return {
        "pinfer": f"{pe} T={pt}",
        "pinfer_ts": pmed,
        "llama": f"{le} T={lt}",
        "llama_ts": lmed,
        "ratio": ratio,
        "ci_lo": lo,
        "ci_hi": hi,
        "target": TARGET,
        "pass": ratio >= TARGET,
    }


def render(manifest: dict, rows: list[dict], dt: dict, membw: dict, gemv: dict) -> str:
    L = [
        f"# M5 decode: pinfer against llama.cpp, Qwen3-1.7B Q8_0 {TEST}",
        "",
        f"Campaign `{manifest.get('campaign')}`, kind `{manifest.get('kind')}`; valid runs only, "
        f"median and IQR of tok/s. Bootstrap: {BOOTSTRAP:,} resamples, seed {SEED}.",
        "",
        "| engine | T | n | median | IQR | streamed GB/s | % of membw read |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        mb = membw.get(r["threads"])
        pct = f"{100 * r['streamed_gb_s'] / mb:.0f} %" if mb else "–"
        L.append(
            f"| {r['engine']} | {r['threads']} | {r['n_valid']}/{r['attempts']} | {r['median_ts']:.3f} "
            f"| {r['q1_ts']:.3f}–{r['q3_ts']:.3f} | {r['streamed_gb_s']:.2f} | {pct} |"
        )
    L += ["", f"Streamed bytes per token: {STREAMED / 1e9:.3f} GB (file less token_embd).", ""]
    L += ["## pinfer-musl against the others, same T (ratio of medians, 95 % CI)", ""]
    peers = LLAMA + ("pinfer-gnu",)
    L += ["| T | " + " | ".join(peers) + " |", "|---|" + "---|" * len(peers)]
    for r in rows:
        if r["engine"] != PINFER:
            continue
        cells_ = []
        for p in peers:
            k = f"vs_{p}"
            cells_.append(f"{r[k]:.3f} [{r[k + '_lo']:.3f}, {r[k + '_hi']:.3f}] {r[k + '_words']}" if k in r else "–")
        L.append(f"| {r['threads']} | " + " | ".join(cells_) + " |")
    if membw:
        L += ["", "## membw read (GB/s, largest size, median)", ""]
        L += ["| T | GB/s |", "|---|---|"] + [f"| {t} | {v:.2f} |" for t, v in sorted(membw.items())]
    if gemv:
        L += ["", "## Q8_0 GEMV, 151936 x 2048 (the 1.7B output head), pinned", ""]
        L += ["| T | GB/s | % of membw read |", "|---|---|---|"]
        for t, v in sorted(gemv.items()):
            mb = membw.get(t)
            L.append(f"| {t} | {v:.2f} | {f'{100 * v / mb:.0f} %' if mb else '–'} |")
    L += [
        "",
        "## Done test (interim, PLAN.md §6, W7)",
        "",
        f"- pinfer best: {dt['pinfer']} at {dt['pinfer_ts']:.3f} tok/s",
        f"- llama.cpp best: {dt['llama']} at {dt['llama_ts']:.3f} tok/s",
        f"- ratio {dt['ratio']:.3f} (95 % CI {dt['ci_lo']:.3f}–{dt['ci_hi']:.3f}) against the target {dt['target']} "
        f"→ **{'PASS' if dt['pass'] else 'FAIL'}**",
        "",
    ]
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("raw", type=Path)
    ap.add_argument("--kernels", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    manifest, runs, ceil = load(a.raw)
    cs = cells(runs)
    rows = build_rows(cs)
    dt = done_test(cs)
    membw = membw_read(ceil)
    gemv = gemv_lines(a.kernels) if a.kernels else {}
    out = a.out or a.raw.parent.parent / "derived" / a.raw.name
    out.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("engine", "threads"), k))
    with open(out / "m5-decode.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    md = render(manifest, rows, dt, membw, gemv)
    (out / "m5-decode.md").write_text(md, encoding="utf-8", newline="\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print(md)
    return 0 if dt["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
