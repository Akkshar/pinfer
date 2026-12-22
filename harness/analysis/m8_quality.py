"""M8 quality campaign: perplexity equivalence and the KLD gates (METHOD.md section 6).

    uv run python analysis/m8_quality.py match <llama.log> <pinfer.tsv> [...pairs] [--max-diff X]
    uv run python analysis/m8_quality.py table data/raw/m8-quality --out data/derived/m8-quality

match: per-chunk NLL of both engines on the same chunks (the laptop check
that they score the same tokens); exit status 1 if any chunk differs by more
than --max-diff nats.

table: the D3 done test for each quantised file: the PPL ratio pinfer /
llama.cpp with its paired-bootstrap 95 % CI (pass: the whole CI within
0.995-1.005), and gates G1-G3 at N = 40. Writes quality.md and quality.json;
nothing in them is typed by hand. Exit status 1 if anything fails.

llama-perplexity's per-chunk NLL is recovered from `--ppl-output-type 1`,
whose third column is the running mean NLL to 6 decimals. Undoing the mean
leaves an error of up to about k * 1e-6 nats in chunk k; the errors telescope,
so the mean over all chunks is good to 5e-7. The first column repeats within a
batch, so the lines are taken in order.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from m4_gates import G1_MAX_RATIO, G2_MAX_RATIO, G3_MAX_DROP_PP, fmt, stats  # noqa: E402

SEED = 20261225
RESAMPLES = 10_000
MARGIN = (0.995, 1.005)
SCORED = 255  # per 512-token chunk
CHUNKS_PPL = 584
CHUNKS_KLD = 40
QUANTS = ("q8_0", "q4_0")
TOKENS_FNV = "9214dea0119c2d34"  # wikitext-2 test, equal to llama-perplexity's ids (data/raw/m8/match/)
PPL_IDENT = {"numerics": "quant", "kv": "f16", "n_ctx": 512, "chunks_in_text": CHUNKS_PPL, "tokens_fnv1a": TOKENS_FNV, "isa": "dotprod"}
KLD_IDENT = {"numerics": "quant", "kv": "f16", "n_ctx": 512, "isa": "dotprod"}
PINFER_STEPS = ("kld-pinfer-f16", "kld-pinfer-llama", "ppl-pinfer")

LLAMA_ROW = re.compile(r"^\s*(\d+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s*$", re.M)
FINAL = re.compile(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)")
CHUNKS_HEAD = re.compile(r"calculating perplexity over (\d+) chunks, n_ctx=(\d+), batch_size=(\d+), n_seq=(\d+)")


def llama_chunks(path: Path) -> tuple[np.ndarray, tuple[float, float]]:
    """Per-chunk mean NLL and the final PPL of a finished llama-perplexity run."""
    text = path.read_text(encoding="utf-8", errors="replace")
    head, final = CHUNKS_HEAD.search(text), FINAL.search(text)
    if head is None or final is None:
        raise SystemExit(f"{path}: not a finished llama-perplexity run")
    n, n_ctx, _, n_seq = (int(g) for g in head.groups())
    if n_ctx != 512:
        raise SystemExit(f"{path}: n_ctx {n_ctx}")
    rows = LLAMA_ROW.findall(text[head.end() :])
    if len(rows) != n:
        raise SystemExit(f"{path}: {len(rows)} chunk lines, {n} expected (needs --ppl-output-type 1)")
    for i, r in enumerate(rows):
        if int(r[0]) != i // n_seq * n_seq * n_ctx:
            raise SystemExit(f"{path}: chunk line {i} is out of order")
    running = np.array([float(r[2]) for r in rows])
    return np.diff(running * np.arange(1, n + 1), prepend=0.0), (float(final[1]), float(final[2]))


def pinfer_chunks(path: Path) -> tuple[np.ndarray, dict, tuple[float, float]]:
    """Per-chunk mean NLL, the run's identity and PPL +/- of a `pinfer eval ppl` file."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if lines[0] != "# pinfer-ppl 1":
        raise SystemExit(f"{path}: not a pinfer-ppl file")
    ident = json.loads(lines[1][2:])["id"]
    rows = [x.split("\t") for x in lines[3:] if not x.startswith("#")]
    if [int(r[0]) for r in rows] != list(range(len(rows))) or any(int(r[1]) != SCORED for r in rows):
        raise SystemExit(f"{path}: chunks missing or of another size")
    s, s2 = (np.array([float(r[i]) for r in rows]) for i in (2, 3))
    n = SCORED * len(rows)
    mean = s.sum() / n
    ppl = float(np.exp(mean))
    return s / SCORED, ident, (ppl, float(np.sqrt((s2.sum() / n - mean**2) / (n - 1)) * ppl))


def equivalence(d: np.ndarray) -> dict:
    """PPL ratio from the paired per-chunk NLL differences (METHOD.md 6.4)."""
    rng = np.random.default_rng(SEED)
    means = d[rng.integers(0, len(d), (RESAMPLES, len(d)))].mean(axis=1)
    lo, hi = np.exp(np.percentile(means, [2.5, 97.5]))
    return {
        "ratio": float(np.exp(d.mean())),
        "ci95": [float(lo), float(hi)],
        "sd_chunk_diff": float(d.std(ddof=1)),
        "chunks": len(d),
        "pass": bool(lo >= MARGIN[0] and hi <= MARGIN[1]),
        "ci_contains_1": bool(lo <= 1.0 <= hi),
    }


def require(where: Path, got: dict, want: dict) -> None:
    """Refuse a run made with another model, text or setting."""
    bad = {k: got.get(k) for k, v in want.items() if got.get(k) != v}
    if bad:
        raise SystemExit(f"{where}: {bad}, expected { {k: want[k] for k in bad} }")


def pinfer_commits(log: Path) -> set[str]:
    """Commits of the pinfer binaries behind a block's pinfer results.

    A KLD step belongs to the start in which it exited cleanly. `eval ppl` resumes, so its chunks may
    come from any start between the end of the llama.cpp PPL step, which precedes it, and its own end."""
    commit, done, ppl = None, {}, set()
    ppl_open = False
    for line in log.read_text(encoding="utf-8").splitlines():
        if m := re.search(r" block \S+ start, .*pinfer ([0-9a-f]{40}),", line):
            commit = m[1]
        elif m := re.search(r"Z (\S+): rc=0, ", line):
            if m[1] == "ppl-llama":
                ppl_open, ppl = True, set()
            elif m[1] in PINFER_STEPS:
                done[m[1]] = {commit}
        if ppl_open:
            ppl.add(commit)
            if "ppl-pinfer" in done:
                done["ppl-pinfer"], ppl_open = ppl, False
    if set(done) != set(PINFER_STEPS) or None in set().union(*done.values()):
        raise SystemExit(f"{log}: no recorded clean exit or commit for {sorted(set(PINFER_STEPS) - set(done))}")
    return set().union(*done.values())


def match(pairs: list[str], max_diff: float) -> int:
    worst = 0.0
    for a, b in zip(pairs[::2], pairs[1::2], strict=True):
        la, _ = llama_chunks(Path(a))
        pb, _, _ = pinfer_chunks(Path(b))
        n = min(len(la), len(pb))  # both start at chunk 0
        la, pb = la[:n], pb[:n]
        d = pb - la
        if not np.isfinite(d).all():
            raise SystemExit(f"{b}: a per-chunk NLL is not finite")
        worst = max(worst, float(np.abs(d).max()))
        print(
            f"{Path(b).name}: {len(d)} chunks, PPL llama.cpp {np.exp(la.mean()):.4f}, pinfer {np.exp(pb.mean()):.4f}; per-chunk NLL difference: "
            f"mean {d.mean():+.6f}, sd {d.std(ddof=1):.6f}, max |d| {np.abs(d).max():.6f}; "
            f"correlation {np.corrcoef(la, pb)[0, 1]:.6f}"
        )
    print(f"max |d| {worst:.6f} {'<=' if worst <= max_diff else '>'} {max_diff}")
    return int(worst > max_diff)


def kld_chunks(log: Path) -> int:
    """Completed chunks of a KLD run. A run that was cut off has a table header too, so count its rows
    (llama.cpp prints one per chunk); pinfer's own runs state the count in their JSON."""
    js = log.with_suffix(".json")
    if js.exists():
        j = json.loads(js.read_text(encoding="utf-8"))
        return j["chunks"] if j["summary"]["count"] == j["chunks"] * SCORED else 0
    ids = [int(m) for m in re.findall(r"^ +(\d+) +[\d.]+ ±", log.read_text(encoding="utf-8", errors="replace"), re.M)]
    return len(ids) if ids == list(range(1, len(ids) + 1)) else 0


def kld_gates(d: Path, q: str) -> dict:
    logs = {
        "llama_vs_f16": d / f"llama-{q}-vs-f16.log",
        "pinfer_vs_f16": d / f"pinfer-{q}-vs-f16.log",
        "pinfer_vs_llama": d / f"pinfer-{q}-vs-llama-{q}.log",
        "floor": d / "llama-nofa-vs-llama-fa.log",
    }
    chunks = {k: kld_chunks(f) for k, f in logs.items()}
    if set(chunks.values()) != {CHUNKS_KLD}:
        raise SystemExit(f"{d}: chunks {chunks}, {CHUNKS_KLD} expected in each")
    for k, base in (("pinfer_vs_f16", "1.7b-f16.kld"), ("pinfer_vs_llama", f"1.7b-{q}.kld")):
        js = logs[k].with_suffix(".json")
        require(js, json.loads(js.read_text(encoding="utf-8")), KLD_IDENT | {"model": f"qwen3-1.7b-{q}.gguf", "base": base})
    r = {k: stats(f) for k, f in logs.items()} | {"chunks": chunks}
    tok = r["pinfer_vs_f16"].get("tokens")
    r["G1_ratio"] = r["pinfer_vs_f16"]["kld"][0] / r["llama_vs_f16"]["kld"][0]
    r["G2_ratio"] = r["pinfer_vs_llama"]["kld"][0] / r["floor"]["kld"][0]
    r["G3_drop_pp"] = r["floor"]["top"][0] - r["pinfer_vs_llama"]["top"][0]
    r["G1_pass"] = r["G1_ratio"] <= G1_MAX_RATIO
    r["G2_pass"] = r["G2_ratio"] <= G2_MAX_RATIO
    r["G3_pass"] = r["G3_drop_pp"] <= G3_MAX_DROP_PP
    r["tokens_equal"] = tok is not None and tok[0] == CHUNKS_KLD * 512
    return r


def health(path: Path) -> dict:
    """Peak temperature, throttle bits and lowest clock of a block's 5 s samples."""
    rows = [x.split() for x in path.read_text().splitlines() if x and not x.startswith("#")]
    if not rows:
        return {"samples": 0}
    temp = [float(r[1]) for r in rows]
    words = [int(r[2], 16) for r in rows]
    bits = 0
    for w in words:
        bits |= w
    return {
        "samples": len(rows),
        "max_temp_c": max(temp),
        "samples_above_75c": sum(t > 75.0 for t in temp),
        "throttled_bits": hex(bits),
        "soft_limit_samples": sum(bool(w & 0x8) for w in words),  # active now, not the sticky bit 19
        "hard_limit_samples": sum(bool(w & 0x7) for w in words),  # under-voltage, capped or throttled
        "min_clock_ghz": min(float(r[3]) for r in rows) / 1e9,
    }


def pauses(paths: list[Path]) -> dict:
    """Pauses made by pi/m8-pace.sh to keep the chip cool, over all starts of a block."""
    secs = [float(m) for p in paths for m in re.findall(r" resume pid .* after ([0-9.]+) s$", p.read_text(), re.M)]
    return {"count": len(secs), "seconds": round(sum(secs), 1)}


def table(raw: Path, out: Path) -> int:
    for f in ("quality.md", "quality.json"):  # a refused run must not leave an older verdict behind
        (out / f).unlink(missing_ok=True)
    rows, commits = [], set()
    for q in QUANTS:
        d = raw / q
        commits |= pinfer_commits(d / "block.log")
        la, lf = llama_chunks(d / "ppl-llama.log")
        pb, ident, pf = pinfer_chunks(d / "ppl-pinfer.tsv")
        if len(la) != CHUNKS_PPL or len(pb) != CHUNKS_PPL or ident["model"] != f"qwen3-1.7b-{q}.gguf":
            raise SystemExit(f"{d}: {len(la)} and {len(pb)} chunks of {ident['model']}, {CHUNKS_PPL} expected")
        require(d / "ppl-pinfer.tsv", ident, PPL_IDENT)
        row = {
            "model": f"qwen3-1.7b-{q}",
            "ppl_llama": lf,
            "ppl_chunks": {"llama": len(la), "pinfer": len(pb)},
            "ppl_pinfer": pf,
            "ppl": equivalence(pb - la),
            "kld": kld_gates(d, q),
            "health": [{"file": h.name, **health(h)} for h in sorted(d.glob("health-*.txt"))],
            "paused": pauses(sorted(d.glob("pace-*.log"))),
        }
        k = row["kld"]
        row["pass"] = row["ppl"]["pass"] and k["G1_pass"] and k["G2_pass"] and k["G3_pass"] and k["tokens_equal"]
        rows.append(row)
    if len(commits) != 1:
        raise SystemExit(f"{raw}: pinfer results from several builds: {sorted(commits)}")
    commit = commits.pop()
    ok = all(r["pass"] for r in rows)
    yes = lambda b: "yes" if b else "**no**"  # noqa: E731
    src = raw.as_posix()
    md = [
        "# M8 quality: pinfer against llama.cpp b13385 on Qwen3-1.7B (docs/METHOD.md §6)",
        "",
        f"Generated by `harness/analysis/m8_quality.py table` from `{src}/<quant>/`. All quantised runs on the "
        "Raspberry Pi 5;",
        f"the F16 base is from the x86 build of the same llama.cpp. pinfer commit `{commit}`.",
        "",
        "## Perplexity (§6.4)",
        "",
        f"wikitext-2 test, {CHUNKS_PPL} chunks × 512 tokens, {CHUNKS_PPL * SCORED:,} scored tokens. Ratio = pinfer / llama.cpp =",
        "exp(mean paired per-chunk NLL difference); CI: paired bootstrap over chunks, "
        f"{RESAMPLES:,} resamples, percentile, seed {SEED}.",
        f"Pass: the whole 95 % CI lies within {MARGIN[0]}–{MARGIN[1]}.",
        "The ± after a PPL is that engine's own uncertainty over tokens. The engines score the same tokens, so it cancels in the "
        "ratio; compare them by the CI, not by whether the ± ranges overlap.",
        "",
        "| model | PPL llama.cpp | PPL pinfer | ratio | 95 % CI | within ±0.5 % | CI contains 1 | SD of chunk differences |",
        "|---|---:|---:|---:|---|---|---|---:|",
    ]
    for r in rows:
        e = r["ppl"]
        md.append(
            f"| {r['model']} | {fmt(list(r['ppl_llama']), 4)} | {fmt(list(r['ppl_pinfer']), 4)} | {e['ratio']:.5f} "
            f"| {e['ci95'][0]:.5f}–{e['ci95'][1]:.5f} | {yes(e['pass'])} | {yes(e['ci_contains_1'])} | {e['sd_chunk_diff']:.4f} |"
        )
    md += [
        "",
        f"## KL divergence and same-top-p (§6.2, N = {CHUNKS_KLD} chunks, {CHUNKS_KLD * SCORED:,} scored tokens)",
        "",
        f"G1: KLD(pinfer vs F16) ≤ {G1_MAX_RATIO} × llama.cpp's. G2: KLD(pinfer vs llama.cpp) ≤ {G2_MAX_RATIO} × the floor.",
        f"G3: same-top-p ≥ the floor's − {G3_MAX_DROP_PP} pp. The floor is llama.cpp without flash attention scored against itself with it.",
        "",
        "| model | KLD llama.cpp vs F16 | KLD pinfer vs F16 | G1 ratio | KLD pinfer vs llama.cpp | KLD floor | G2 ratio "
        "| same-top pinfer vs llama.cpp | same-top floor | G3 drop (pp) | pass |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        k = r["kld"]
        md.append(
            f"| {r['model']} | {fmt(k['llama_vs_f16']['kld'])} | {fmt(k['pinfer_vs_f16']['kld'])} | {k['G1_ratio']:.3f} "
            f"| {fmt(k['pinfer_vs_llama']['kld'])} | {fmt(k['floor']['kld'])} | {k['G2_ratio']:.3f} "
            f"| {fmt(k['pinfer_vs_llama']['top'], 3)} % | {fmt(k['floor']['top'], 3)} % | {k['G3_drop_pp']:+.3f} "
            f"| {yes(k['G1_pass'] and k['G2_pass'] and k['G3_pass'] and k['tokens_equal'])} |"
        )
    md += ["", "Completed chunks, counted in each run's output:", ""]
    for r in rows:
        c, p = r["kld"]["chunks"], r["ppl_chunks"]
        md.append(
            f"- {r['model']}: KLD llama.cpp vs F16 {c['llama_vs_f16']}, pinfer vs F16 {c['pinfer_vs_f16']}, pinfer vs "
            f"llama.cpp {c['pinfer_vs_llama']}, floor {c['floor']}; perplexity llama.cpp {p['llama']}, pinfer {p['pinfer']}."
        )
    md += ["", "## Pi state during the runs (recorded, not a gate for quality)", ""]
    for r in rows:
        if not r["health"]:
            md.append(f"- {r['model']}: **no health samples**.")
        for h in r["health"]:
            if not h["samples"]:
                md.append(f"- {r['model']}, `{h['file']}`: no samples.")
                continue
            md.append(
                f"- {r['model']}, `{h['file']}`: {h['samples']} samples, peak {h['max_temp_c']:.1f} °C "
                f"({h['samples_above_75c']} above the 75 °C gate), throttle bits {h['throttled_bits']}; soft temperature "
                f"limit active in {h['soft_limit_samples']} samples, under-voltage or hard throttling in "
                f"{h['hard_limit_samples']}; lowest clock {h['min_clock_ghz']:.3f} GHz."
            )
        if r["paused"]["count"]:
            md.append(
                f"- {r['model']}: the engine was paused {r['paused']['count']} times to cool down, "
                f"{r['paused']['seconds'] / 60:.0f} min in all (`pi/m8-pace.sh`)."
            )
    if any(h["samples"] and (h["samples_above_75c"] or int(h["throttled_bits"], 16)) for r in rows for h in r["health"]):
        md += [
            "",
            "These runs were outside the 75 °C validity gate. Heat changes how long they take, not what they compute, "
            "so the quality figures stand, but none of their timings may be used as speed figures.",
        ]
    md += ["", f"**D3 verdict: {'PASS' if ok else 'FAIL'}.**", ""]
    out.mkdir(parents=True, exist_ok=True)
    (out / "quality.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
    (out / "quality.json").write_text(json.dumps({"pinfer_commit": commit, "rows": rows, "all_pass": ok}, indent=1) + "\n", encoding="utf-8", newline="\n")
    sys.stdout.buffer.write(("\n".join(md) + "\n").encode("utf-8"))
    return int(not ok)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("match")
    m.add_argument("files", nargs="+")
    m.add_argument("--max-diff", type=float, default=0.05)
    t = sub.add_parser("table")
    t.add_argument("raw", type=Path)
    t.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    return match(a.files, a.max_diff) if a.cmd == "match" else table(a.raw, a.out)


if __name__ == "__main__":
    sys.exit(main())
