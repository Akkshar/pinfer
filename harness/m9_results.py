"""After pi/m9-pull.sh: check the new campaigns, then print what each gap and each "(check)" of docs/writeup-1.md needs.

    uv run python m9_results.py                         the v3 campaigns that are in data/raw
    uv run python m9_results.py --version v2            those of another version
    uv run python m9_results.py results-v1a results-v1b any others (the same questions put to older data)

It writes nothing. Exit code 1 if a campaign fails a validity rule of METHOD.md. The numbers come from report.py's own
functions, so they agree with the tables that report.py will write once claims.toml names the new campaigns.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import report as R

NAMES = ("pilot-{}", "pilot-{}-d2048", "results-{}a", "results-{}b", "results-{}d-d2048", "results-{}c-d2048")
HEAT = ("throttled_now", "sticky_new", "temp_max", "start_temp", "clock_dip", "canary_p")  # pi/m9-chain.sh
GATE_C = 75.0
PILOT_RUNS = 18  # pi/m9-chain.sh
Q8, Q4, S8, S4 = R.MODELS[2], R.MODELS[3], R.MODELS[0], R.MODELS[1]


def check_campaign(root: Path, name: str) -> tuple[list[str], str]:
    """(problems, one line about the campaign)."""
    raw = root / "data" / "raw" / name
    man = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
    recs = [json.loads(x) for x in (raw / "runs.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    runs = [r for r in recs if not r.get("warmup") and not (r.get("measure") or {}).get("stopped")]
    bad = [r for r in runs if not r["verdict"]["valid"]]
    why = Counter(w for r in bad for w in r["verdict"].get("reasons", []))
    temps = [r["thermal"]["temp_c_max"] for r in runs if (r.get("thermal") or {}).get("temp_c_max") is not None]
    P = []
    if not man.get("complete"):
        P.append("not complete")
    if heat := {k: v for k, v in why.items() if k.startswith(HEAT)}:
        P.append(f"heat, throttle or clock reasons: {heat}")
    if name.startswith("pilot") and len(runs) - len(bad) < PILOT_RUNS:
        P.append(f"only {len(runs) - len(bad)} of {PILOT_RUNS} valid pilot runs")
    if runs and len(bad) > R.INVALID_LIMIT * len(runs):
        P.append(f"{len(bad)} of {len(runs)} attempts invalid, over {R.INVALID_LIMIT:.0%}")
    if hot := [r["run_id"] for r in runs if r["verdict"]["valid"] and ((r.get("thermal") or {}).get("temp_c_max") or 0) > GATE_C]:
        P.append(f"counted as valid above {GATE_C:.0f} °C: {hot}")
    kernels = {s.get("kernel") for s in man.get("sessions", [])}
    if len(kernels) != 1:
        P.append(f"kernels differ: {sorted(map(str, kernels))}")
    if man.get("kind") == "results":
        P += [f"{s['session']}: ceilings missing at the {p}" for s in man["sessions"] for p in ("start", "end")
              if not R.ceilings_ok(s.get(f"ceilings_{p}"))]
    top = f"{max(temps):.1f} °C" if temps else "not recorded"
    return P, f"{len(runs) - len(bad)} valid of {len(runs)} attempts {dict(why) or ''}, hottest {top}, {len(man.get('sessions', []))} session(s)"


def load(root: Path, names: list[str]) -> R.Data:
    cfg = {} if any(n.startswith("results-v1") for n in names) else {"threads": {"tg128@d2048": [1, 2, 3]}}
    return R.campaigns(root, cfg, names)


def gaps(d: R.Data) -> list[tuple[str, str]]:
    """(place in the write-up, value) for every [M9] gap that the data can fill."""
    cmp, out = R.comparisons(d), []

    def add(where: str, value) -> None:
        out.append((where, value))

    def rat(m: str, test: str, at="best") -> str:
        r = cmp.get((m, test), {}).get(at)
        if not r:
            return "no data"
        a, b = r["a"], r["b"]
        return f"{r['ratio']:.2f}×   ({R.r_cell(r)}, {r['words']}; T={a[1]} vs {b[0]} T={b[1]})"

    def share(m: str, test: str, i: str) -> str:
        r = cmp.get((m, test), {}).get("best")
        return f"{R.ceiling_pct(d, r[i][0], m, test, r[i][1]):.0f} %" if r else "no data"

    for q, m in (("Q4_0", Q4), ("Q8_0", Q8)):
        add(f"intro and §4: 1.7B {q} tg128, best T", rat(m, "tg128"))
        add(f"intro and §4: 1.7B {q} pp512, best T", rat(m, "pp512"))
    main = next((n for n in d.ceil if (R.PINFER, Q4, "tg128", 1) in d.source and d.source[(R.PINFER, Q4, "tg128", 1)] == n), None)
    if main:
        c = d.ceil[main]
        for t in R.THREADS:
            add(f"§2 table, T={t} (campaign {main})", f"{c.membw[t]:.2f} GB/s | {c.sdot[t]:.0f} GOP/s")
    add("§3: share of read bandwidth, 1.7B Q4_0 tg128, pinfer", share(Q4, "tg128", "a"))
    add("§3: the same, llama.cpp", share(Q4, "tg128", "b"))
    add("§4: share of SDOT peak, 1.7B Q8_0 pp512, pinfer", share(Q8, "pp512", "a"))
    add("§4: 0.6B Q8_0 pp512, best T", rat(S8, "pp512"))
    add("§4: 0.6B Q4_0 pp512, best T", rat(S4, "pp512"))
    add("§4: 1.7B Q8_0 pp512 at T=4 (never without the best-T ratio)", rat(Q8, "pp512", 4))
    for q, m in (("Q8_0", Q8), ("Q4_0", Q4)):
        p, g = (R.best(d, [R.PINFER], m, t) for t in ("pp512", "tg128"))
        if p and g and (four := R.ts(d, R.PINFER, m, "tg128", 4)):
            pp4, best_pp = R.med(R.ts(d, R.PINFER, m, "pp512", 4)), R.med(R.ts(d, R.PINFER, m, "pp512", p[1]))
            lost = [100 * (1 - R.med(four) / R.med(R.ts(d, R.PINFER, m, "tg128", g[1]))), 100 * (1 - pp4 / best_pp)]
            add(f"§5 table, {q}", f"prompt T={p[1]} | generation T={g[1]} | with 4 for both: generation {lost[0]:.0f} % slower, prompt {lost[1]:.0f} %")
    f = R.facts(d)
    if "rss_ratio/min" in f:
        add("§10: peak memory, pinfer / llama.cpp", f"{f['rss_ratio/min']:.2f} to {f['rss_ratio/max']:.2f}")
    for (m, test), by in cmp.items():
        if test == "tg128@d2048":
            for at, r in by.items():
                x = [R.med(R.ts(d, e, m, test, t)) for e, t in (r["a"], r["b"])]
                add(f"§9: {' '.join(R.name(m))}, {'best T' if at == 'best' else f'T={at}'}", f"{x[0]:.2f} vs {x[1]:.2f} tok/s, {R.r_cell(r)}, {r['words']}"
                    + (f"; {share(m, test, 'a')} vs {share(m, test, 'b')} of the read bandwidth, KV cache counted" if at == "best" else ""))
    return out


def expectations(d: R.Data) -> list[tuple[str, bool, str]]:
    """The write-up's "(check)" sentences as tests: (sentence, holds, the numbers)."""
    out = []

    def series(e, m: str, test: str) -> list[float]:
        """Medians at T=1..4; for llama.cpp of the faster build at each T."""
        got = [R.best(d, e, m, test, [t]) for t in R.THREADS]
        return [R.med(R.ts(d, b[0], m, test, b[1])) for b in got if b]

    def fmt(x: list[float]) -> str:
        return " / ".join(f"{v:.2f}" for v in x)

    p, q = [R.PINFER], R.LLAMA
    at4 = d.ceil.get(d.source.get((R.PINFER, Q4, "tg128", 1)))
    if at4 and len(at4.membw) == 4:
        bw, sd = [at4.membw[t] for t in R.THREADS], [at4.sdot[t] for t in R.THREADS]
        out.append(("§2: SDOT grows with every core, read bandwidth does not grow",
                    max(bw) <= 1.03 * bw[0] and sd[3] > 3.8 * sd[0], f"read {fmt(bw)} GB/s; SDOT {fmt(sd)}"))
    a, b, a8, b8 = series(p, Q4, "tg128"), series(q, Q4, "tg128"), series(p, Q8, "tg128"), series(q, Q8, "tg128")
    if min(map(len, (a, b, a8, b8))) == 4:
        out += [
            ("§3: 1.7B Q4_0 is fastest at T=2 in both engines, slower at 3 and 4",
             all(x[1] == max(x) and x[3] < x[2] < x[1] for x in (a, b)), f"pinfer {fmt(a)}; llama.cpp {fmt(b)}"),
            ("§3, §5 and README: in Q8_0 pinfer is fastest on one thread, llama.cpp about equally fast on one and two (within 3 %), and three or four are slower for both",
             a8[0] == max(a8) and abs(b8[1] / b8[0] - 1) <= 0.03 and all(max(x[2:]) < min(x[:2]) for x in (a8, b8)), f"pinfer {fmt(a8)}; llama.cpp {fmt(b8)}"),
            ("README: Q8_0 generation with two or more threads each: llama.cpp's median is higher", all(x < y for x, y in zip(a8[1:], b8[1:], strict=True)),
             f"pinfer {fmt(a8)}; llama.cpp {fmt(b8)}"),
            ("§3: Q8_0 generation nearly equal (best T within 5 %)", abs(max(a8) / max(b8) - 1) <= 0.05, f"ratio {max(a8) / max(b8):.3f}"),
            ("§3: Q4_0: llama.cpp ahead, close on one core (within 5 %), the gap opens with threads",
             max(a) < 0.97 * max(b) and a[0] >= 0.95 * b[0] and a[3] / b[3] < a[1] / b[1] < a[0] / b[0],
             "ratio at T=1..4: " + fmt([x / y for x, y in zip(a, b, strict=True)])),
        ]
    a, b, a8, b8 = series(p, Q4, "pp512"), series(q, Q4, "pp512"), series(p, Q8, "pp512"), series(q, Q8, "pp512")
    if min(map(len, (a, b, a8, b8))) == 4:
        out += [
            ("§4: a third and fourth core help pinfer's prompt", all(x[1] < x[2] < x[3] for x in (a, a8)), f"Q4_0 {fmt(a)}; Q8_0 {fmt(a8)}"),
            ("§5: llama.cpp's Q4_0 prompts are fastest at T=4", b[3] == max(b), f"llama.cpp {fmt(b)}"),
            ("§4: Q4_0: llama.cpp is faster (over 3 %)", max(a) < 0.97 * max(b), f"ratio {max(a) / max(b):.3f}"),
            ("§4, §5 and README: 1.7B Q8_0: llama.cpp's prompts are fastest at T=3 and slower at T=4", b8[2] == max(b8) and b8[3] < 0.97 * b8[2], f"llama.cpp {fmt(b8)}"),
        ]
    small = series(q, "qwen3-0.6b-q8_0", "pp512")
    if len(small) == 4:
        out.append(("§5: 0.6B Q8_0: llama.cpp's prompts are fastest at T=4", small[3] == max(small), f"llama.cpp {fmt(small)}"))
    for e, who in ((p, "pinfer"), (q, "llama.cpp")):
        for m in R.MODELS:
            if len(x := series(e, m, "tg128@d2048")) == 3:
                out.append((f"§9: {m} after the long prompt: {who} is fastest at T=3 of 1 to 3", x[2] == max(x), fmt(x)))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("campaigns", nargs="*")
    ap.add_argument("--version", default="v3")
    ap.add_argument("--root", type=Path, default=R.ROOT)
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    here = [n for n in (a.campaigns or [x.format(a.version) for x in NAMES]) if a.campaigns or (a.root / "data" / "raw" / n / "runs.jsonl").exists()]
    if not here:
        print(f"no {a.version} campaign in data/raw; run pi/m9-pull.sh first")
        return 1
    print("== 1. Are the runs valid?")
    failed = []
    for n in here:
        problems, about = check_campaign(a.root, n)
        print(f"{'FAIL' if problems else 'ok  '} {n}: {about}")
        for x in problems:
            print(f"       {x}")
        failed += [n] * bool(problems)
    good = [n for n in here if n not in failed and not n.startswith("pilot")]
    if good:
        d = load(a.root, good)
        # Only the two ceilings that the tables use; RESULTS.md lists every drift.
        for x in (x for x in d.drift if "peakops sdot" in x or ("membw read" in x and "512 MiB" in x)):
            print(f"note   ceiling drift: {x}")
        print("\n== 2. The gaps of docs/writeup-1.md")
        for where, value in gaps(d):
            print(f"{where:<62} {value}")
        print('\n== 3. Its "(check)" sentences')
        for sentence, holds, numbers in expectations(d):
            print(f"{'holds' if holds else 'FALSE'}  {sentence}\n         {numbers}")
    if failed:
        print(f"\nNot used above: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
