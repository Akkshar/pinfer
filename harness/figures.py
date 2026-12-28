"""The four figures of docs/writeup-1.md, as SVG text. harness/report.py writes them and checks them like its tables.

They show the 1.7B model, except the time split, which shows both sizes. Every speed and every ceiling is the campaign's
own, through report.py's functions. The titles state findings by hand: read them again when the data changes. The perplexity figure reads the table that M8's own script made from its raw data.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import report as R

W = 760
FACE = "#ffffff"
INK, SOFT, GRID = "#191919", "#666666", "#e2e2e2"
# One colour per engine in every figure, and three others for the parts of pinfer's time.
PINFER, LLAMA = "#257de0", "#f47230"
PARTS = (("matrix products", "#6a4ce2"), ("attention", "#00b894"), ("everything else", "#b8b8b8"))
BIG = "qwen3-1.7b"
BITS = {"q8_0": "8-bit (Q8_0)", "q4_0": "4-bit (Q4_0)"}


def text(x: float, y: float, s: str, size: int = 12, fill: str = INK, anchor: str = "start", weight: str = "") -> str:
    s = s.replace("&", "&amp;").replace("<", "&lt;")
    bold = f' font-weight="{weight}"' if weight else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}"{bold}>{s}</text>'


def line(x0: float, y0: float, x1: float, y1: float, stroke: str = GRID, width: float = 1, dash: str = "") -> str:
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{stroke}" stroke-width="{width}"{d}/>'


def dot(x: float, y: float, colour: str, tip: str = "") -> str:
    """pinfer is a circle and llama.cpp a square, so the two differ without colour too."""
    t = f"<title>{tip}</title>" if tip else ""
    look = f'fill="{colour}" stroke="{FACE}" stroke-width="2"'
    if colour == LLAMA:
        return f'<rect x="{x - 5:.1f}" y="{y - 5:.1f}" width="10" height="10" {look}>{t}</rect>'
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" {look}>{t}</circle>'


def engines(x: float, y: float) -> list[str]:
    x += 6
    return [dot(x, y - 4, PINFER), text(x + 10, y, "pinfer"), dot(x + 70, y - 4, LLAMA), text(x + 80, y, "llama.cpp (its faster build)")]


def page(height: float, title: str, sub: str, body: list[str], notes: list[str]) -> str:
    foot = [text(24, height + 18 * i, n, 11, SOFT) for i, n in enumerate(notes)]
    full = height + 18 * len(notes)
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {full:.0f}" font-family="system-ui, sans-serif" role="img">',
        f"<title>{title}</title>", f'<rect width="{W}" height="{full:.0f}" fill="{FACE}"/>',
        text(24, 30, title, 16, weight="600"), text(24, 50, sub, 12, SOFT), *body, *foot, "</svg>"]) + "\n"


def speed(d: R.Data, builds, model: str, test: str, t: int) -> float | None:
    """Median tok/s at one thread count, of the faster build where there are two."""
    b = R.best(d, builds, model, test, [t])
    return R.med(R.ts(d, b[0], model, test, t)) if b else None


def ticks(top: float) -> list[float]:
    step = next(s for s in (1, 2, 5, 10, 20, 25, 50, 100, 200) if top / s <= 5)
    return [step * i for i in range(math.ceil(top / step) + 1)]


def threads(d: R.Data) -> str:
    """Tokens per second against threads: prompt on the left, generation on the right."""
    pw, ph, left, gap, y0, dy = 290, 150, 60, 80, 118, 205
    S = engines(24, 74)
    for col, (test, head) in enumerate((("pp512", "Reading the prompt"), ("tg128", "Generating text"))):
        px = left + col * (pw + gap)
        S.append(text(px, y0 - 24, head, 13, weight="600"))
        val = {(q, e, t): v for q in BITS for t in R.THREADS
               for e, who in ((PINFER, [R.PINFER]), (LLAMA, R.LLAMA))
               if (v := speed(d, who, f"{BIG}-{q}", test, t))}
        if not val:
            continue
        marks = ticks(max(val.values()))
        for row, (q, bits) in enumerate(BITS.items()):
            py = y0 + row * dy
            X = lambda t: px + 24 + (t - 1) * (pw - 48) / 3  # noqa: B023, E731
            Y = lambda v: py + ph - v / marks[-1] * ph  # noqa: B023, E731
            S.append(text(px, py - 8, bits, 11, SOFT))
            for m in marks:
                S += [line(px, Y(m), px + pw, Y(m), "#999" if m == 0 else GRID), text(px - 8, Y(m) + 4, f"{m:g}", 11, SOFT, "end")]
            S += [text(X(t), py + ph + 17, str(t), 11, SOFT, "middle") for t in R.THREADS]
            for e in (LLAMA, PINFER):
                pts = [(t, val[q, e, t]) for t in R.THREADS if (q, e, t) in val]
                if not pts:
                    continue
                S.append(f'<polyline fill="none" stroke="{e}" stroke-width="2" points="{" ".join(f"{X(t):.1f},{Y(v):.1f}" for t, v in pts)}"/>')
                who = "pinfer" if e == PINFER else "llama.cpp"
                S += [dot(X(t), Y(v), e, f"{who}, {t} threads: {v:.2f} tok/s") for t, v in pts]
                # The best value only, above or below its line, wherever the other engine is not.
                t, v = max(pts, key=lambda p: p[1])
                other = val.get((q, LLAMA if e == PINFER else PINFER, t), 0)
                S.append(text(X(t), Y(v) + (-11 if v >= other else 20), f"{v:.1f}", 11, INK, "middle", "600"))
    S.append(text(W / 2, y0 + dy + ph + 36, "threads", 12, SOFT, "middle"))
    return page(y0 + dy + ph + 62, "Threads help the prompt, but hardly help generation", "Qwen3-1.7B, tokens per second", S,
                [f"Medians of {R.n_range(d)} runs. The number marks each engine's best thread count. The left and right scales differ."])


def share(rec: dict) -> list[float]:
    """Percent of the measured time in the matrix products, in attention and in everything else."""
    ops = {}
    for o in rec["ops"]:
        ops[o["name"]] = ops.get(o["name"], 0) + o["ticks"]
    wall = rec["wall_ticks"]
    prod = sum(v for k, v in ops.items() if R.is_product(k))
    att = ops.get("attention", 0)
    return [100 * prod / wall, 100 * att / wall, 100 * (wall - prod - att) / wall]


def time_split(d: R.Data) -> str:
    x0, x1, bar, step = 210, W - 30, 22, 32
    by = {(m, rec["test"], rec["n_threads"]): rec for m, rec in d.profs}
    S, y = [], 74
    for i, (part, colour) in enumerate(PARTS):
        S += [f'<rect x="{24 + 150 * i}" y="{y - 10}" width="11" height="11" rx="2" fill="{colour}"/>', text(41 + 150 * i, y, part)]
    y = 112
    for test, head in (("pp512", "Reading a 512-token prompt"), ("tg128", "Generating text")):
        S.append(text(24, y, head, 13, weight="600"))
        y += 14
        for m in R.MODELS[::-1]:
            b = R.best(d, [R.PINFER], m, test)
            if not b or (m, test, b[1]) not in by:
                continue
            size, quant = m.removeprefix("qwen3-").split("-")
            S.append(text(x0 - 10, y + 15, f"{size.upper()} {BITS[quant].split()[0]}, {b[1]} thread{'s' if b[1] > 1 else ''}", 12, INK, "end"))
            x = float(x0)
            for (part, colour), p in zip(PARTS, share(by[m, test, b[1]]), strict=True):
                w = (x1 - x0) * p / 100
                S.append(f'<rect x="{x:.1f}" y="{y}" width="{max(w - 2, 0.5):.1f}" height="{bar}" rx="2" fill="{colour}">'
                         f"<title>{part}: {p:.1f} %</title></rect>")
                if w > 34:  # white on violet; the lighter two need dark ink
                    S.append(text(x + (w - 2) / 2, y + 15, f"{p:.0f} %", 11, FACE if colour == PARTS[0][1] else INK, "middle"))
                x += w
            y += step
        y += 30
    return page(y - 4, "Attention costs far more in the prompt than in generation", "Share of pinfer's time, at its best thread count", S,
                ["One profiled run per bar, made with timers in the engine. Shares too small to label can be read in ROOFLINE.md."])


def roofline(d: R.Data) -> str:
    c = d.ceil[next(d.source[k] for k in d.source if k[1].startswith(BIG))]
    x0, y0, x1, y1 = 70, 104, W - 40, 440
    lx, ly = (0.0, 3.0), (1.0, 3.0)
    X = lambda v: x0 + (math.log10(v) - lx[0]) / (lx[1] - lx[0]) * (x1 - x0)  # noqa: E731
    Y = lambda v: y1 - (math.log10(v) - ly[0]) / (ly[1] - ly[0]) * (y1 - y0)  # noqa: E731
    S = engines(24, 74)
    for v in (10, 30, 100, 300, 1000):
        S += [line(x0, Y(v), x1, Y(v)), text(x0 - 8, Y(v) + 4, str(v), 11, SOFT, "end")]
    S += [text(X(v), y1 + 17, str(v), 11, SOFT, "middle") for v in (1, 3, 10, 30, 100, 300, 1000)]
    bw, peak = c.membw[4], c.sdot[4]
    S.append(f'<polyline fill="none" stroke="{INK}" stroke-width="2" points="{X(1):.1f},{Y(bw):.1f} {X(peak / bw):.1f},{Y(peak):.1f} {x1},{Y(peak):.1f}"/>')
    S += [text(x1, Y(peak) - 8, f"arithmetic limit, four cores: {peak:.0f} GOP/s", 12, INK, "end"),
          text(X(9), Y(9 * bw) - 10, f"memory limit: {bw:.1f} GB/s", 12, INK, "end")]
    groups: dict[tuple, dict] = {}
    for p in R.points(d):
        if p["label"].startswith("Qwen3-1.7B") and "@" not in p["label"]:
            groups.setdefault((p["x"], p["label"]), {})[PINFER if p["engine"] == R.PINFER else LLAMA] = p
    for (x, label), pair in groups.items():
        pp = label.endswith("pp512")
        what = f"{'prompt' if pp else 'generation'}, {'8' if 'Q8_0' in label else '4'}-bit"
        for e, p in sorted(pair.items()):
            S.append(dot(X(x), Y(p["y"]), e, f"{label}, {p['engine']} T={p['t']}: {p['y']:.0f} GOP/s"))
        nums = " / ".join(f"{pair[e]['y']:.0f}" for e in (PINFER, LLAMA) if e in pair)
        low = max(Y(p["y"]) for p in pair.values())
        side, dx = ("end", -14) if pp and "Q8_0" in label else ("start", 14)  # the two prompt groups stand close together
        S += [text(X(x) + dx, low + 8, what, 12, INK, side), text(X(x) + dx, low + 23, nums, 11, SOFT, side)]
    S += [text((x0 + x1) / 2, y1 + 38, "matrix operations per weight byte read from memory", 12, SOFT, "middle"),
          text(x0 - 40, y0 - 12, "GOP/s", 11, SOFT)]
    return page(y1 + 66, "Generation runs close to the memory limit, the prompt far below the arithmetic limit",
                "Qwen3-1.7B, each engine at its best thread count. The small numbers are GOP/s, pinfer / llama.cpp.", S,
                ["Both scales are logarithmic. The memory limit is the read bandwidth measured with four threads; with fewer it can be a little higher.",
                 "llama.cpp's horizontal position for the prompt is assumed equal to pinfer's. It was not measured."])


def perplexity(quality: dict) -> str:
    x0, x1, y0, step = 170, W - 60, 118, 58
    lo, hi = 0.994, 1.006
    X = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)  # noqa: E731
    rows = quality["rows"]
    y1 = y0 + step * len(rows)
    S = [f'<rect x="{X(0.995):.1f}" y="{y0}" width="{X(1.005) - X(0.995):.1f}" height="{y1 - y0}" fill="#eef1f4"/>',
         text(X(1), y0 - 24, "allowed range, fixed before the test: 0.995 to 1.005", 12, SOFT, "middle"),
         line(X(1), y0 - 8, X(1), y1, "#999", 1, "4 3")]
    for v in (0.995, 1.0, 1.005):
        S.append(text(X(v), y1 + 18, f"{v:.3f}", 11, SOFT, "middle"))
    for i, r in enumerate(rows):
        a, b = r["ppl"]["ci95"]
        m, y = r["ppl"]["ratio"], y0 + step * (i + 0.5)
        S += [text(x0 - 14, y + 4, BITS[r["model"].rsplit("-", 1)[1]], 12, INK, "end"),
              line(X(a), y, X(b), y, PINFER, 3), line(X(a), y - 6, X(a), y + 6, PINFER, 2), line(X(b), y - 6, X(b), y + 6, PINFER, 2),
              dot(X(m), y, PINFER, f"{m:.5f} [{a:.5f}, {b:.5f}]"), text(X(b) + 12, y + 4, f"{m:.5f}", 12, INK, weight="600")]
    n = rows[0]["ppl"]["chunks"]
    return page(y1 + 66, "pinfer predicts the test text as well as llama.cpp, within half a percent", "Qwen3-1.7B, perplexity of pinfer divided by perplexity of llama.cpp",
                [*S, text(X(1), y1 + 38, "ratio (1 = the same; lower is better for pinfer)", 12, SOFT, "middle")],
                [f"wikitext-2 test set, {n} chunks of 512 tokens. The bars are 95 % confidence intervals."])


def figures(d: R.Data, root: Path) -> dict[Path, str]:
    out = {"fig-roofline.svg": roofline(d), "fig-threads.svg": threads(d)}
    if d.profs:
        out["fig-time.svg"] = time_split(d)
    if q := d.cfg.get("quality"):
        out["fig-perplexity.svg"] = perplexity(json.loads((root / q).read_text(encoding="utf-8")))
    return {root / "docs" / k: v for k, v in out.items()}
