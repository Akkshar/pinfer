"""Campaign v4p in docs/RESULTS.md and under the README's table (report.py, once claims.toml names the two days).

v4_prompt.py decides what may be said; this file only words it. Written while day 1 was running, before any speed of the
campaign had been read, so that the outcome cannot shape what is reported next to it.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import v4_prompt as V
from baseline_table import BOOTSTRAP, load

BEFORE, WITH = "891e21e", "190508b"
LOG = "data/raw/v4p-logs/v4-chain.log"  # pi/v4-chain.sh writes one line per started day
COUNT = re.compile(r"(\S+): kernel lines: (\d+) in (\d+) s\s*$")
IST = timezone(timedelta(hours=5, minutes=30))
# METHOD.md §12: said whatever the outcome.
GATE = ("Fused multiply-add changes the last digits of the output. It passed both full-text accuracy checks and failed one smaller "
        "check, because of a single token ([fast-math.md]({fast_math})).")
AGAIN = "Generation was not measured again"


def _day(raw: Path) -> dict:
    man, runs, _ = load(raw)
    real = [r for r in runs if not r.get("warmup") and not (r.get("measure") or {}).get("stopped")]
    at = [r["start"]["laptop_utc_ms_est"] / 1000 for r in real]
    return {
        "first": datetime.fromtimestamp(min(at), IST), "last": datetime.fromtimestamp(max(at), IST),
        "attempts": len(real), "invalid": sum(not r["verdict"]["valid"] for r in real),
        "hottest": max(r["thermal"]["temp_c_max"] for r in real), "boots": sorted({s["boot_id"] for s in man["sessions"]}),
    }


def kernel_lines(log: Path, names: list[str]) -> list[tuple[int, int]]:
    """Per day (lines, seconds), added up if a day was resumed. METHOD.md §12 wants them reported, so they must be there."""
    got = {n: [] for n in names}
    for line in log.read_text(encoding="utf-8").splitlines() if log.exists() else []:
        if (m := COUNT.search(line)) and m[1] in got:
            got[m[1]].append((int(m[2]), int(m[3])))
    if missing := [n for n, v in got.items() if not v]:
        raise ValueError(f"{log}: no kernel-line count for {', '.join(missing)}")
    return [(sum(a for a, _ in v), sum(b for _, b in v)) for v in got.values()]


def read(root: Path, names: list[str]) -> dict:
    """v4_prompt.read(), and what the report says about each day. No days and no cells if a rule was broken."""
    if len(names) != 2:
        raise ValueError(f"[report].v4p names two days, not {names}")
    raws = [root / "data" / "raw" / n for n in names]
    x = V.read(*raws) | {"names": list(names), "days": [], "kernel": []}
    if x["cells"]:
        x |= {"days": [_day(r) for r in raws], "kernel": kernel_lines(root / LOG, names)}
    return x


def facts(x: dict) -> dict[str, float | str]:
    """For claims.toml: v4p_ratio/<new_old | new_llama | old_llama>/<model>, with _lo, _hi and v4p_words."""
    f: dict[str, float | str] = {}
    for m, c in x["cells"].items():
        for which in ("new_old", "new_llama", "old_llama"):
            r, k = c[which], f"{which}/{m}"
            f |= {f"v4p_ratio/{k}": r["ratio"], f"v4p_ratio_lo/{k}": r["lo"], f"v4p_ratio_hi/{k}": r["hi"], f"v4p_words/{k}": r["words"]}
    return f


def _why_not(x: dict) -> str:
    more = f" and {len(x['problems']) - 3} more" if len(x["problems"]) > 3 else ""
    return f"No speed is given for it, because the campaign broke a rule of METHOD.md §12: {'; '.join(x['problems'][:3])}{more}."


def _pause(x: dict) -> str:
    """METHOD.md §12 calls the two sessions days. They can share a calendar date, so the report says how far apart they were."""
    return f"{(x['days'][1]['first'] - x['days'][0]['last']).total_seconds() / 3600:.0f} h"


def note(x: dict, order, name, again: str = AGAIN) -> str:
    """A paragraph under the README's table: how the engine on main reads prompts, compared with the one in the table."""
    lead = f"**The engine on `main` is newer ({WITH}, with fused multiply-add).** "
    end = f"{again}. {GATE.format(fast_math='docs/fast-math.md')}"
    if x["problems"]:
        return lead + _why_not(x) + " " + end

    def each(which: str) -> str:
        rows = [(" ".join(name(m)), x["cells"][m][which]) for m in order if m in x["cells"]]
        said = [f"{r['ratio']:.3f} ({n}{', level' if r['words'] == 'parity' else ''})" for n, r in rows if r["words"] != V.DIFFER]
        unsaid = [n for n, r in rows if r["words"] == V.DIFFER]
        if unsaid:
            said.append(f"no claim for {' and '.join(unsaid)}, because the two sessions differ too much")
        return ", ".join(said)

    return (lead + f"Ratios of its {V.TEST} speed, measured in two sessions, the second {_pause(x)} after the first. To the engine in the table: {each('new_old')}. "
            f"To llama.cpp: {each('new_llama')}. " + end)


def section(x: dict, order, name, again: str = AGAIN) -> list[str]:
    """The lines for RESULTS.md."""
    L = [f"## The engine on main: {V.TEST} with fused multiply-add", ""]
    tail = [f"{again}. " + GATE.format(fast_math="fast-math.md"), ""]
    if x["problems"]:
        return [*L, _why_not(x), "", *tail]
    n1, n2 = x["names"]
    L += [f"`{n1}` and `{n2}`, {V.TEST} at T={' and '.join(map(str, V.THREADS))}, {V.N} runs per cell on each day, all engines in the same "
          f"campaign. Before: engine commit {BEFORE}, the one measured above. With: {WITH}, which uses fused multiply-add in its f32 code. Each "
          "engine is taken at the build and thread count that is fastest over both days (in brackets). "
          f"A day here is a session: day 2 began {_pause(x)} after day 1 had ended.", "",
          "Median tok/s, day 1 / day 2:", "", "| Model | before | with | llama.cpp |", "|" + "---|" * 4]
    rows = [m for m in order if m in x["cells"]]
    for m in rows:
        c = x["cells"][m]

        def speed(k: str, c=c) -> str:
            e, t = c["best"][k]
            build = e.removeprefix("llama-") + ", " if k == "llama" else ""
            return f"{c['ts'][k][0]:.2f} / {c['ts'][k][1]:.2f} ({build}{t})"

        L.append(f"| {' '.join(name(m))} | {speed('old')} | {speed('new')} | {speed('llama')} |")
    L += ["", f"Ratios of medians, taken inside each day. Both days: their geometric mean, with a bootstrap 95 % CI ({BOOTSTRAP:,} resamples inside "
          "each day) that does not include the choice of T. A cell counts as faster or slower only if both days show it, and gets no claim if the "
          f"days' ratios differ by more than {V.DAY_SHIFT:.0%} (METHOD.md §12).", "",
          "| Model | Comparison | Both days | Day 1 | Day 2 | In words |", "|" + "---|" * 6]
    for m in rows:
        for which, label in (("new_old", "with / before"), ("new_llama", "with / llama.cpp"), ("old_llama", "before / llama.cpp")):
            r = x["cells"][m][which]
            cols = [f"{q['ratio']:.3f} [{q['lo']:.3f}, {q['hi']:.3f}]" for q in (r, *r["days"])]
            L.append(f"| {' '.join(name(m))} | {label} | {' | '.join(cols)} | {r['words']} |")
    L += ["", "| Day | Runs, IST | Attempts | Invalid | Hottest | Kernel log lines meanwhile |", "|" + "---|" * 6]
    for i, (d, (lines, secs)) in enumerate(zip(x["days"], x["kernel"], strict=True), 1):
        L.append(f"| {i} | {d['first']:%Y-%m-%d %H:%M} to {d['last']:%Y-%m-%d %H:%M} | {d['attempts']} | {d['invalid']} | {d['hottest']:.1f} °C "
                 f"| {lines} in {secs / 60:.0f} min |")
    same = x["days"][0]["boots"] == x["days"][1]["boots"] and len(x["days"][0]["boots"]) == 1
    return [*L, "", "Both days ran without a reboot in between. " * same + tail[0], ""]
