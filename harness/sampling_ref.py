"""Independent numpy reference for the pinfer-sample crate.

It implements llama.cpp's sampler rules (b13385, src/llama-sampler.cpp) in
the order of llama.cpp's default chain, penalties -> top-k -> top-p -> min-p
-> temperature -> dist, with the same f32 rounding points as the Rust code,
plus the crate's documented RNG (xoshiro256** seeded by SplitMix64). It
writes `crates/pinfer-sample/tests/data/sampling_cases.json`; the Rust test
`crates/pinfer-sample/tests/reference.rs` must reproduce every case: the
kept token ids exactly, the final probabilities within 1e-6 and the seeded
draws exactly.

    python harness/sampling_ref.py --out crates/pinfer-sample/tests/data/sampling_cases.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

f32 = np.float32
M64 = (1 << 64) - 1
DRAWS = 64
# Cases whose cut-offs sit closer than this to a threshold are rejected, so
# 1-ulp libm differences between platforms cannot flip a result.
MARGIN = 1e-5


class Rng:
    def __init__(self, seed: int):
        sm = seed & M64
        self.s = []
        for _ in range(4):
            sm = (sm + 0x9E3779B97F4A7C15) & M64
            z = sm
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
            self.s.append(z ^ (z >> 31))

    @staticmethod
    def _rotl(x: int, k: int) -> int:
        return ((x << k) | (x >> (64 - k))) & M64

    def next_u64(self) -> int:
        s = self.s
        result = (self._rotl((s[1] * 5) & M64, 7) * 9) & M64
        t = (s[1] << 17) & M64
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = self._rotl(s[3], 45)
        return result

    def next_f64(self) -> float:
        return (self.next_u64() >> 11) * (1.0 / (1 << 53))


def sort_desc(c):
    return sorted(c, key=lambda x: (-float(x[1]), x[0]))


def softmax(c):
    mx = max(x[1] for x in c)
    e = [math.exp(float(f32(x[1] - mx))) for x in c]
    s = 0.0
    for v in e:
        s += v
    return [(x[0], x[1], f32(v / s)) for x, v in zip(c, e)]


def penalties(c, history, cfg):
    n = cfg["repeat_last_n"]
    rp, fp, pp = f32(cfg["repeat_penalty"]), f32(cfg["frequency_penalty"]), f32(cfg["presence_penalty"])
    if n == 0 or (rp == 1 and fp == 0 and pp == 0):
        return c
    counts = {}
    for t in history[-n:] if len(history) > n else history:
        counts[t] = counts.get(t, 0) + 1
    out = []
    for i, logit in c:
        if i in counts:
            logit = logit * rp if logit <= 0 else logit / rp
            logit = f32(logit - (f32(counts[i]) * fp + pp))
        out.append((i, f32(logit)))
    return out


def filtered(logits, history, cfg):
    """Return (ids, probs) of the candidates left, best first."""
    c = [(i, f32(v)) for i, v in enumerate(logits)]
    c = penalties(c, history, cfg)
    if cfg["temperature"] <= 0:
        best = sort_desc(c)[0]
        return [best[0]], [1.0]
    k = cfg["top_k"]
    if k > 0:
        c = sort_desc(c)[: min(k, len(c))]
    p = f32(cfg["top_p"])
    if p < 1:
        c = softmax(sort_desc(c))
        cum, last = f32(0), len(c)
        for i, x in enumerate(c):
            cum = f32(cum + x[2])
            if abs(float(cum) - float(p)) < MARGIN:
                raise ValueError("top-p cut too close to the threshold")
            if cum >= p:
                last = i + 1
                break
        c = [(x[0], x[1]) for x in c[:last]]
    mp = f32(cfg["min_p"])
    if mp > 0:
        mx = max(x[1] for x in c)
        min_logit = f32(mx + f32(np.log(mp)))
        if any(abs(float(x[1]) - float(min_logit)) < MARGIN for x in c):
            raise ValueError("min-p cut too close to the threshold")
        kept = [x for x in c if x[1] >= min_logit]
        c = kept if kept else sort_desc(c)[:1]
    t = f32(cfg["temperature"])
    c = [(x[0], f32(x[1] / t)) for x in c]
    c = softmax(sort_desc(c))
    return [x[0] for x in c], [float(x[2]) for x in c]


def draws(ids, probs, cfg):
    if cfg["temperature"] <= 0:
        return [ids[0]] * DRAWS
    rng = Rng(cfg["seed"])
    total = 0.0
    for p in probs:
        total += p
    out = []
    for _ in range(DRAWS):
        target = rng.next_f64() * total
        cum, pick = 0.0, ids[-1]
        for i, p in zip(ids, probs):
            cum += p
            if abs(target - cum) < 1e-9:
                raise ValueError("draw too close to a boundary")
            if target < cum:
                pick = i
                break
        out.append(pick)
    return out


BASE = dict(
    temperature=0.8,
    top_k=40,
    top_p=0.95,
    min_p=0.05,
    repeat_penalty=1.0,
    frequency_penalty=0.0,
    presence_penalty=0.0,
    repeat_last_n=64,
    seed=0,
)


def configs():
    off = dict(top_k=0, top_p=1.0, min_p=0.0)
    return [
        ("greedy", dict(temperature=0.0)),
        ("greedy-penalties", dict(temperature=0.0, repeat_penalty=1.3, repeat_last_n=8)),
        ("top-k-5", dict(temperature=1.0, **{**off, "top_k": 5}, seed=1)),
        ("top-k-1", dict(temperature=1.0, **{**off, "top_k": 1}, seed=2)),
        ("top-p-0.8", dict(temperature=1.0, **{**off, "top_p": 0.8}, seed=3)),
        ("top-p-0.01", dict(temperature=1.0, **{**off, "top_p": 0.01}, seed=4)),
        ("min-p-0.1", dict(temperature=1.0, **{**off, "min_p": 0.1}, seed=5)),
        ("temperature-0.7", dict(temperature=0.7, **off, seed=6)),
        ("defaults", dict(seed=7)),
        (
            "defaults-penalties",
            dict(seed=8, repeat_penalty=1.3, frequency_penalty=0.2, presence_penalty=0.1, repeat_last_n=8),
        ),
        ("hot-top-k-10", dict(temperature=5.0, **{**off, "top_k": 10}, seed=9)),
    ]


def make_cases():
    rng = np.random.default_rng(20261220)
    vectors = []
    for n in (16, 64, 1000):
        v = (rng.standard_normal(n) * 3).astype(np.float32)
        v[n // 2] = v[1]  # an exact tie
        vectors.append(v)
    cases = []
    for vi, v in enumerate(vectors):
        history = [int(x) for x in rng.integers(0, len(v), 12)]
        for name, over in configs():
            cfg = {**BASE, **over}
            ids, probs = filtered(v.tolist(), history, cfg)
            cases.append(
                dict(
                    name=f"{name}/v{vi}",
                    logits=[float(x) for x in v],
                    history=history,
                    config=cfg,
                    ids=ids,
                    probs=probs,
                    draws=draws(ids, probs, cfg),
                )
            )
    return cases


def rng_check():
    r = Rng(0)
    return [str(r.next_u64()) for _ in range(4)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    doc = {
        "generator": "harness/sampling_ref.py",
        "draws_per_case": DRAWS,
        "rng_seed0_u64": rng_check(),
        "cases": make_cases(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(doc['cases'])} cases -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
