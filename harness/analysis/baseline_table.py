"""Build the llama.cpp baseline table from raw campaign data only (PLAN.md §4, W2).

    uv run python analysis/baseline_table.py ../data/raw/<campaign> [--out ../data/derived/<campaign>]

Reads `manifest.json`, `runs.jsonl` and `ceilings/*.jsonl` written by
`pinfer-lab campaign run` and writes `baseline.csv` and `baseline.md`. Nothing
else goes in: every number in the table can be traced to a raw record.

Per cell (engine, model, test, T): the valid, non-warm-up runs' tok/s
(llama-bench `avg_ts`, one rep per run), median and IQR (numpy linear
percentiles), the attempts and invalid attempts of that (engine, model, T),
and the median peak RSS. With two engines, the ratio of medians
engine0/engine1 gets a bootstrap 95 % CI (each engine resampled on its own,
10,000 resamples, fixed seed) and the PLAN.md §4.4 claim words. Ceilings that
moved > 3 % between a session's start and end are flagged. A pilot campaign
gets a banner: it is never the baseline. The rules are in docs/METHOD.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

BOOTSTRAP = 10_000
SEED = 20261225
# W2 done test (PLAN.md §6.1).
MEMBW_READ_1T = (13.8, 0.15)
SDOT_PER_CORE = (153.6, 0.95)
METHOD_MD = Path(__file__).resolve().parents[2] / "docs" / "METHOD.md"
TG_ANCHOR_RE = re.compile(r"Qwen3-0\.6B Q4_0 tg128, best cell: within ±(\d+) % of ([\d.]+) tok/s")


def tg_anchor(method_md: Path = METHOD_MD) -> tuple[float, float]:
    """The 0.6B Q4_0 tg sanity anchor (tok/s, tolerance), read from METHOD.md §5."""
    m = TG_ANCHOR_RE.search(method_md.read_text(encoding="utf-8"))
    if not m:
        raise ValueError(f"no 0.6B Q4_0 tg anchor line in {method_md}")
    return float(m.group(2)), int(m.group(1)) / 100


def load_jsonl(path: Path) -> list[dict]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def load(raw: Path) -> tuple[dict, list[dict], list[dict]]:
    manifest = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
    runs_path = raw / "runs.jsonl"
    runs = load_jsonl(runs_path) if runs_path.exists() else []
    ceil = []
    for p in sorted((raw / "ceilings").glob("*.jsonl")) if (raw / "ceilings").exists() else []:
        for rec in load_jsonl(p):
            rec["_file"] = p.name
            ceil.append(rec)
    return manifest, runs, ceil


def quartiles(x: list[float]) -> tuple[float, float, float]:
    q1, med, q3 = np.percentile(np.asarray(x, dtype=float), [25, 50, 75])
    return float(q1), float(med), float(q3)


def boot_ratio(a: list[float], b: list[float], rng: np.random.Generator) -> tuple[float, float]:
    a_, b_ = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ma = np.median(a_[rng.integers(0, len(a_), (BOOTSTRAP, len(a_)))], axis=1)
    mb = np.median(b_[rng.integers(0, len(b_), (BOOTSTRAP, len(b_)))], axis=1)
    lo, hi = np.percentile(ma / mb, [2.5, 97.5])
    return float(lo), float(hi)


def claim_words(ratio: float, lo: float, hi: float, name: str) -> str:
    """PLAN.md §4.4 claim words for a ratio of medians and its 95 % CI."""
    if lo > 1.0 and ratio >= 1.03:
        return f"{name} faster"
    if hi < 1.0 and ratio <= 0.97:
        return f"{name} slower"
    if lo >= 0.97 and hi <= 1.03:
        return "parity"
    return "no detectable difference"


def ceiling_drift(ceil: list[dict], limit: float = 0.03) -> list[str]:
    """Start vs end of each session: > limit relative change flags the campaign."""
    vals = defaultdict(dict)
    for r in ceil:
        parts = r.get("_file", "").split("-")
        if len(parts) < 3 or parts[1] not in ("start", "end"):
            continue
        if r.get("tool") == "membw" and "gbps_median" in r:
            key = (parts[0], f"membw {r['kernel']} T={r['threads']} {fmt_size(int(r['size_bytes']))}")
            vals[key][parts[1]] = float(r["gbps_median"])
        elif r.get("tool") == "peakops" and "gops_median" in r:
            key = (parts[0], f"peakops {r['kernel']} T={r['threads']}")
            vals[key][parts[1]] = float(r["gops_median"])
    out = []
    for (session, what), v in sorted(vals.items()):
        if "start" in v and "end" in v and v["start"] > 0:
            d = v["end"] / v["start"] - 1.0
            if abs(d) > limit:
                out.append(f"{session} {what}: {v['start']:.2f} → {v['end']:.2f} ({d:+.1%})")
    return out


def cells(runs: list[dict]) -> dict:
    """(engine, model, test, T) -> tok/s list, attempts, invalid, rss."""
    combo = defaultdict(lambda: {"attempts": 0, "invalid": 0, "tests": set(), "quant": ""})
    cell = defaultdict(lambda: {"ts": [], "rss_kb": []})
    seen_valid = set()
    for r in runs:
        if r.get("warmup"):
            continue
        # A run id counts once: a resumed session never re-runs a valid id,
        # but a copied or concatenated file must not double-count either.
        if (r.get("verdict") or {}).get("valid"):
            if r.get("run_id") in seen_valid:
                continue
            seen_valid.add(r.get("run_id"))
        key = (r["engine"], r["model"], int(r["threads"]))
        c = combo[key]
        c["quant"] = r.get("quant", "")
        if (r.get("measure") or {}).get("stopped"):
            continue
        c["attempts"] += 1
        valid = bool((r.get("verdict") or {}).get("valid"))
        if not valid:
            c["invalid"] += 1
            continue
        rss = (r.get("measure") or {}).get("maxrss_kb")
        for res in r.get("results", []):
            c["tests"].add(res["test"])
            k = (key[0], key[1], res["test"], key[2])
            cell[k]["ts"].append(float(res["avg_ts"]))
            if rss is not None:
                cell[k]["rss_kb"].append(float(rss))
    out = {}
    tests = sorted({t for c in combo.values() for t in c["tests"]}, key=lambda t: (t[:2] != "pp", t))
    for (e, m, t), c in combo.items():
        for test in tests:
            k = (e, m, test, t)
            out[k] = {
                "ts": cell[k]["ts"],
                "rss_kb": cell[k]["rss_kb"],
                "attempts": c["attempts"],
                "invalid": c["invalid"],
                "quant": c["quant"],
            }
    return out


def table_rows(manifest: dict, runs: list[dict]) -> list[dict]:
    cs = cells(runs)
    engines = sorted({k[0] for k in cs})
    rng = np.random.default_rng(SEED)
    rows = []
    for k in sorted(cs, key=lambda k: (k[1], k[2][:2] != "pp", k[2], k[3], k[0])):
        e, m, test, t = k
        c = cs[k]
        row = {
            "campaign": manifest.get("campaign"),
            "kind": manifest.get("kind"),
            "engine": e,
            "model": m,
            "quant": c["quant"],
            "test": test,
            "threads": t,
            "n_valid": len(c["ts"]),
            "attempts": c["attempts"],
            "invalid": c["invalid"],
        }
        if c["ts"]:
            q1, med, q3 = quartiles(c["ts"])
            row |= {"median_ts": med, "q1_ts": q1, "q3_ts": q3, "min_ts": min(c["ts"]), "max_ts": max(c["ts"])}
        if c["rss_kb"]:
            row["peak_rss_kb_median"] = float(np.median(c["rss_kb"]))
        peers = {pe: cs.get((pe, m, test, t), {}).get("ts", []) for pe in engines}
        meds = {pe: float(np.median(v)) for pe, v in peers.items() if v}
        if meds:
            row["best_engine"] = max(meds, key=meds.get)
        if len(engines) == 2 and all(peers[pe] for pe in engines):
            a, b = peers[engines[0]], peers[engines[1]]
            lo, hi = boot_ratio(a, b, rng)
            ratio = meds[engines[0]] / meds[engines[1]]
            row |= {
                "ratio_name": f"{engines[0]}/{engines[1]}",
                "ratio": ratio,
                "ratio_ci_lo": lo,
                "ratio_ci_hi": hi,
                "ratio_words": claim_words(ratio, lo, hi, engines[0]),
            }
        rows.append(row)
    return rows


def ceilings_summary(ceil: list[dict]) -> tuple[dict, dict]:
    membw = defaultdict(list)
    peak = defaultdict(list)
    for r in ceil:
        if r.get("tool") == "membw" and "gbps_median" in r:
            membw[(r["kernel"], int(r["threads"]), int(r["size_bytes"]))].append(float(r["gbps_median"]))
        elif r.get("tool") == "peakops" and "gops_median" in r:
            peak[(r["kernel"], int(r["threads"]))].append(r)
    return membw, peak


def fmt_size(n: int) -> str:
    for unit, s in (("GiB", 1 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)):
        if n >= s and n % s == 0:
            return f"{n // s} {unit}"
    return f"{n} B"


def fmt(x, nd=2) -> str:
    return "–" if x is None else f"{x:.{nd}f}"


def done_checks(rows: list[dict], membw: dict, peak: dict) -> list[str]:
    out = []
    reads = {k: v for k, v in membw.items() if k[0] == "read" and k[1] == 1 and k[2] >= 256 << 20}
    if reads:
        k = max(reads)
        v = float(np.median(reads[k]))
        ref, tol = MEMBW_READ_1T
        ok = abs(v - ref) <= tol * ref
        out.append(f"membw read T=1 {fmt_size(k[2])}: {v:.2f} GB/s vs {ref} ±{tol:.0%} → {'PASS' if ok else 'FAIL'}")
    else:
        out.append("membw read T=1 (>= 256 MiB): no data")
    if ("sdot", 1) in peak:
        v = float(np.median([r["gops_per_core_median"] for r in peak[("sdot", 1)]]))
        ref, frac = SDOT_PER_CORE
        out.append(
            f"peakops sdot T=1: {v:.1f} GOP/s per core vs ≥ {frac:.0%} of {ref} → {'PASS' if v >= frac * ref else 'FAIL'}"
        )
    else:
        out.append("peakops sdot T=1: no data")
    tg = [r for r in rows if r["model"] == "qwen3-0.6b-q4_0" and r["test"] == "tg128" and "median_ts" in r]
    if tg:
        best = max(tg, key=lambda r: r["median_ts"])
        ref, tol = tg_anchor()
        ok = abs(best["median_ts"] - ref) <= tol * ref
        out.append(
            f"Qwen3-0.6B Q4_0 {best['test']} best ({best['engine']}, T={best['threads']}): "
            f"{best['median_ts']:.1f} tok/s vs ~{ref} ±{tol:.0%} (sanity, METHOD.md §5) → {'PASS' if ok else 'FAIL'}"
        )
    else:
        out.append("Qwen3-0.6B Q4_0 tg128: no data")
    return out


def render_md(manifest: dict, runs: list[dict], rows: list[dict], ceil: list[dict], raw: Path) -> str:
    sessions = manifest.get("sessions", [])
    kernels = sorted({s.get("kernel", "?") for s in sessions})
    real = [r for r in runs if not r.get("warmup")]
    invalid = sum(1 for r in real if not (r.get("verdict") or {}).get("valid"))
    engines = sorted({r["engine"] for r in rows})
    name = manifest.get("campaign")
    L = [f"# llama.cpp baseline table: {name}", ""]
    if manifest.get("kind") == "pilot":
        L += [f"> **PILOT, not the baseline.** Kernel {', '.join(kernels)}. Never report these numbers as the baseline.", ""]
    L += [
        f"Generated by `harness/analysis/baseline_table.py` from `data/raw/{raw.name}/` only. Do not edit by hand.",
        "",
        f"- Kind: {manifest.get('kind')}; spec git {manifest.get('spec_git') or 'uncommitted'}"
        f"{' (dirty)' if manifest.get('spec_dirty') else ''}; blob sha256 {manifest.get('spec_blob_sha256') or '–'}",
        f"- Kernel(s): {', '.join(kernels)}; sessions: {len(sessions)}",
        f"- Valid runs: {manifest.get('valid_runs', '?')} of {manifest.get('planned_runs', '?')} planned; "
        f"attempts {len(real)}, invalid {invalid} ({(invalid / len(real) if real else 0):.1%})",
        "- Method: one llama-bench process per run gives every test (`-r 1`); value = tok/s (`avg_ts`). "
        "Cells show median [Q1–Q3] (n valid). Ratio = median/median with a bootstrap 95 % CI "
        f"({BOOTSTRAP:,} resamples per engine, seed {SEED}). Invalid % = invalid attempts of that (engine, model, T).",
        "",
    ]
    by_model = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)
    for model, mrows in by_model.items():
        L += [f"## {model}", ""]
        head = ["test", "T"] + engines + ["best"]
        if len(engines) == 2:
            head.append(f"{engines[0]}/{engines[1]} [95 % CI]")
        head += ["invalid %", "peak RSS MB"]
        L += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        keys = sorted({(r["test"], r["threads"]) for r in mrows}, key=lambda k: (k[0][:2] != "pp", k[0], k[1]))
        for test, t in keys:
            group = {r["engine"]: r for r in mrows if r["test"] == test and r["threads"] == t}
            cellv = []
            for e in engines:
                r = group.get(e)
                if r and "median_ts" in r:
                    cellv.append(f"{r['median_ts']:.2f} [{r['q1_ts']:.2f}–{r['q3_ts']:.2f}] ({r['n_valid']})")
                else:
                    cellv.append("–")
            any_r = next(iter(group.values()))
            line = [test, str(t)] + cellv + [any_r.get("best_engine", "–")]
            if len(engines) == 2:
                line.append(
                    f"{any_r['ratio']:.3f} [{any_r['ratio_ci_lo']:.3f}–{any_r['ratio_ci_hi']:.3f}] {any_r['ratio_words']}"
                    if "ratio" in any_r
                    else "–"
                )
            inv = [f"{r['invalid'] / r['attempts']:.0%}" if r["attempts"] else "–" for r in group.values()]
            rss = [r["peak_rss_kb_median"] / 1024 for r in group.values() if "peak_rss_kb_median" in r]
            line += ["/".join(inv), fmt(max(rss), 0) if rss else "–"]
            L.append("| " + " | ".join(line) + " |")
        L.append("")
    membw, peak = ceilings_summary(ceil)
    if membw:
        sizes = sorted({k[2] for k in membw})
        L += ["## Ceilings: membw (GB/s, median over session start/end runs)", ""]
        L += ["| kernel | T | " + " | ".join(fmt_size(s) for s in sizes) + " |", "|---|---|" + "---|" * len(sizes)]
        for kern, t in sorted({(k[0], k[1]) for k in membw}):
            vals = [fmt(float(np.median(membw[(kern, t, s)]))) if (kern, t, s) in membw else "–" for s in sizes]
            L.append(f"| {kern} | {t} | " + " | ".join(vals) + " |")
        L.append("")
    if peak:
        L += ["## Ceilings: peakops", "", "| kernel | T | total | per core | % of paper peak | ops/cycle/core |", "|---|---|---|---|---|---|"]
        for (kern, t), recs in sorted(peak.items()):
            med = lambda f: float(np.median([r[f] for r in recs if r.get(f) is not None])) if any(r.get(f) is not None for r in recs) else None  # noqa: E731
            L.append(
                f"| {kern} | {t} | {fmt(med('gops_median'), 1)} {recs[0].get('unit', '')} | {fmt(med('gops_per_core_median'), 1)} | "
                f"{fmt(med('pct_of_paper_peak'), 1)} | {fmt(med('ops_per_cycle_per_core'), 2)} |"
            )
        L.append("")
    drift = ceiling_drift(ceil)
    L += ["## Ceiling drift (start vs end of session, > 3 % flags the campaign)", ""]
    if not ceil:
        L.append("- no ceilings recorded")
    elif not any("-end-" in r.get("_file", "") for r in ceil):
        L.append("- not checked: no end-of-session ceilings (the session stopped before them)")
    else:
        L += [f"- **FLAG** {d}" for d in drift] if drift else ["- none over 3 %"]
    L.append("")
    L += ["## W2 done test (PLAN.md §6.1)", ""] + [f"- {c}" for c in done_checks(rows, membw, peak)] + [""]
    return "\n".join(L)


CSV_FIELDS = [
    "campaign", "kind", "engine", "model", "quant", "test", "threads", "n_valid", "attempts", "invalid",
    "median_ts", "q1_ts", "q3_ts", "min_ts", "max_ts", "peak_rss_kb_median", "best_engine",
    "ratio_name", "ratio", "ratio_ci_lo", "ratio_ci_hi", "ratio_words",
]


def build(raw: Path, out: Path) -> tuple[Path, Path]:
    manifest, runs, ceil = load(raw)
    rows = table_rows(manifest, runs)
    out.mkdir(parents=True, exist_ok=True)
    csv_path, md_path = out / "baseline.csv", out / "baseline.md"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in CSV_FIELDS})
    md_path.write_text(render_md(manifest, runs, rows, ceil, raw), encoding="utf-8", newline="\n")
    return csv_path, md_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("raw", type=Path, help="data/raw/<campaign>")
    ap.add_argument("--out", type=Path, help="default: data/derived/<campaign> next to data/raw")
    a = ap.parse_args(argv)
    raw = a.raw.resolve()
    out = a.out or raw.parent.parent / "derived" / raw.name
    for p in build(raw, out):
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
