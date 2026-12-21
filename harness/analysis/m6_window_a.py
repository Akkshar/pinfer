"""M6 Window A: read the log of pi/m6-kernels.sh and tabulate what it decides.

    uv run python analysis/m6_window_a.py LOG [--out FILE.md]

Sections of the log: the GEMV throughput per type and T, the Q4_0 prefetch
distance sweep, the decode smoke (1.7B Q4_0 tg64, fuse none and all, T=1..4),
the per-op profile, and the ABBA fusion pre-screen. Each timed line is read
with the `state temp_mC=.. throttled=..` lines around it; a block at 75 C or
above, with a throttle bit set now or newly set, is marked invalid and left
out of every table (METHOD.md). Ratios are ratios of medians with the
bootstrap CI and claim words of baseline_table.py.

Exit status 1 if a profile covers less than 95 % of the token time.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from baseline_table import boot_ratio, claim_words  # noqa: E402

SEED = 20270205
TEMP_LIMIT_MC = 75_000
STATE = re.compile(r"^state temp_mC=(\d+) throttled=(0x[0-9a-fA-F]+)")
HEAD = [
    ("gemv", re.compile(r"^ty=(\w+) T=(\d+)")),
    ("ahead", re.compile(r"^ahead=(\d+) T=(\d+)")),
    ("flags", re.compile(r"^flags: T=(\d+) fuse=(\S+)")),
]


def parse(text: str) -> list[dict]:
    """Blocks: {section, kind, key, json: [records], pre, post}."""
    blocks: list[dict] = []
    section = ""
    last = None
    cur = None
    for line in text.splitlines():
        if line.startswith("== "):
            section = line[3:].split(",")[0].split(" (")[0].strip()
            continue
        m = STATE.match(line)
        if m:
            st = (int(m.group(1)), int(m.group(2), 16))
            if cur is not None:
                cur["post"] = st
                cur = None
            last = st
            continue
        for kind, rx in HEAD:
            m = rx.match(line)
            if m:
                cur = {"section": section, "kind": kind, "key": m.groups(), "json": [], "pre": last, "post": None}
                blocks.append(cur)
                break
        else:
            if cur is not None and line.startswith("{"):
                try:
                    cur["json"].append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return blocks


def valid(b: dict) -> bool:
    """The gate: a state reading is required where the script takes one (the sweeps take none)."""
    states = [s for s in (b["pre"], b["post"]) if s]
    if any(t >= TEMP_LIMIT_MC for t, _ in states):
        return False
    for _, thr in states:
        if thr & 0xF:
            return False
    if b["pre"] and b["post"] and (b["post"][1] & ~b["pre"][1]):
        return False
    return True


def med(xs) -> float:
    return float(np.median(xs))


def gemv_tables(blocks: list[dict]) -> tuple[list[str], dict]:
    out = ["## GEMV, 151936 x 2048 (the output head), pinned, GB/s", "", "| type | T | median GB/s | samples | valid |", "|---|---|---|---|---|"]
    best: dict[str, dict[int, float]] = defaultdict(dict)
    for b in blocks:
        if b["kind"] != "gemv" or not b["json"]:
            continue
        ty, t = b["key"][0], int(b["key"][1])
        s = b["json"][-1]["samples_gb_s"]
        ok = valid(b)
        out.append(f"| {ty} | {t} | {med(s):.2f} | {len(s)} | {'yes' if ok else 'NO'} |")
        if ok:
            best[ty][t] = med(s)
    return out, best


def ahead_table(blocks: list[dict]) -> list[str]:
    rows = defaultdict(dict)
    for b in blocks:
        if b["kind"] == "ahead" and b["json"]:
            rows[int(b["key"][1])][int(b["key"][0])] = med(b["json"][-1]["samples_gb_s"])
    out = ["## Q4_0 prefetch distance (PINFER_Q4_AHEAD, bytes), GB/s, no thermal readings in this sweep", ""]
    aheads = sorted({a for r in rows.values() for a in r})
    out += ["| T | " + " | ".join(str(a) for a in aheads) + " |", "|---|" + "---|" * len(aheads)]
    for t in sorted(rows):
        out.append(f"| {t} | " + " | ".join(f"{rows[t][a]:.2f}" if a in rows[t] else "–" for a in aheads) + " |")
    return out


def decode_cells(blocks: list[dict], section_prefix: str) -> dict:
    cells: dict[tuple[int, str], list[float]] = defaultdict(list)
    for b in blocks:
        if b["kind"] == "flags" and b["section"].startswith(section_prefix) and valid(b):
            for j in b["json"]:
                if j.get("tool") == "pinfer bench":
                    cells[(int(b["key"][0]), b["key"][1])] += j["samples_ts"]
    return cells


def smoke_table(blocks: list[dict]) -> tuple[list[str], dict]:
    cells = decode_cells(blocks, "decode smoke")
    out = ["## Decode smoke, 1.7B Q4_0 tg64, tok/s (not greedy)", "", "| T | fuse none | fuse all | all / none |", "|---|---|---|---|"]
    best_t = {}
    for t in sorted({k[0] for k in cells}):
        n, a = cells.get((t, "none")), cells.get((t, "all"))
        r = f"{med(a) / med(n):.3f}" if n and a else "–"
        out.append(f"| {t} | {med(n):.3f} |" if n else f"| {t} | – |")
        out[-1] += f" {med(a):.3f} | {r} |" if a else " – | – |"
        if a:
            best_t[t] = med(a)
    return out, best_t


def prof_section(blocks: list[dict]) -> tuple[list[str], bool]:
    out = ["## Per-op profile (prof build, timers on), 1.7B Q4_0 tg64, greedy", "", "| T | fuse | coverage | tok/s (timers on) | top ops (share of token time) |", "|---|---|---|---|---|"]
    ok = True
    for b in blocks:
        if b["kind"] != "flags" or not b["section"].startswith("per-op profile"):
            continue
        bench = next((j for j in b["json"] if j.get("tool") == "pinfer bench"), None)
        prof = next((j for j in b["json"] if j.get("tool") == "pinfer prof"), None)
        if not prof:
            out.append(f"| {b['key'][0]} | {b['key'][1]} | no prof line | | |")
            continue
        cov = prof["coverage"]
        ok &= cov >= 0.95
        ops = sorted(prof["ops"], key=lambda o: -o["ticks"])[:4]
        wall = prof["wall_ticks"]
        top = ", ".join(f"{o['name']} {o['ticks'] / wall:.0%}" for o in ops)
        ts = f"{med(bench['samples_ts']):.2f}" if bench else "–"
        out.append(f"| {b['key'][0]} | {b['key'][1]} | {cov:.1%}{'' if cov >= 0.95 else ' **LOW**'} | {ts} | {top} |")
    return out, ok


def prescreen_table(blocks: list[dict]) -> list[str]:
    cells: dict[str, list[float]] = defaultdict(list)
    skipped = 0
    t_used = None
    for b in blocks:
        if b["kind"] == "flags" and b["section"].startswith("fusion pre-screen"):
            t_used = int(b["key"][0])
            if not valid(b):
                skipped += 1
                continue
            for j in b["json"]:
                if j.get("tool") == "pinfer bench":
                    cells[b["key"][1]] += j["samples_ts"]
    out = [f"## Fusion pre-screen, 1.7B Q4_0 tg64 greedy, T={t_used}, ABBA (both passes pooled), vs fuse none", "", "| fuse | n | median tok/s | ratio vs none [95 % CI] | claim |", "|---|---|---|---|---|"]
    base = cells.get("none")
    for f in ("none", "norm_quant", "qkv", "gate_up", "rope_kv", "head", "all"):
        c = cells.get(f)
        if not c:
            out.append(f"| {f} | 0 | – | – | no valid runs |")
            continue
        if f == "none" or not base:
            out.append(f"| {f} | {len(c)} | {med(c):.3f} | – | – |")
            continue
        lo, hi = boot_ratio(c, base, np.random.default_rng(SEED))
        r = med(c) / med(base)
        out.append(f"| {f} | {len(c)} | {med(c):.3f} | {r:.3f} [{lo:.3f}, {hi:.3f}] | {claim_words(r, lo, hi, f)} |")
    if skipped:
        out.append("")
        out.append(f"{skipped} pre-screen block(s) failed the temperature/throttle gate and are left out.")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("log", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    text = a.log.read_text(encoding="utf-8", errors="replace")
    blocks = parse(text)
    bad = [b for b in blocks if b["json"] and not valid(b)]
    md = [f"# M6 Window A: {a.log.name}", ""]
    g, best = gemv_tables(blocks)
    md += g + [""]
    md += ahead_table(blocks) + [""]
    s, _ = smoke_table(blocks)
    md += s + [""]
    p, covered = prof_section(blocks)
    md += p + [""]
    md += prescreen_table(blocks) + [""]
    md += [f"Blocks outside the gate (temperature >= {TEMP_LIMIT_MC // 1000} C or a throttle bit): {len(bad)} of {sum(1 for b in blocks if b['json'])}.", ""]
    out = "\n".join(md)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(out, encoding="utf-8", newline="\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print(out)
    return 0 if covered else 1


if __name__ == "__main__":
    sys.exit(main())
