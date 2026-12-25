"""Paired comparison of the quality loss (KLD against F16) of several runs on
the same chunks, from the "so far" lines of llama-perplexity or pinfer logs.

    python harness/analysis/kld_pairs.py BASE.log OTHER.log...

Prints each run's mean KLD and OTHER / BASE with a 95 % interval: paired
bootstrap over chunks, 10,000 resamples, seed 20261225. A chunk's own value is
recovered from the running means, so it carries their rounding.
"""

import re
import sys

import numpy as np

NUM = r"(-?[\d.]+)"
PINFER = re.compile(rf"^chunk +(\d+)/\d+:.*mean KLD {NUM}")
# chunk  PPL ± e  ln-ratio ± e  KLD ± e  ...
LLAMA = re.compile(rf"^ *(\d+) +{NUM} ± +{NUM} +{NUM} ± +{NUM} +{NUM} ± +{NUM}")


def per_chunk(path: str) -> np.ndarray:
    means = []
    for line in open(path, encoding="utf-8", errors="replace"):
        if m := PINFER.match(line):
            means.append((int(m[1]), float(m[2])))
        elif m := LLAMA.match(line):
            means.append((int(m[1]), float(m[6])))
    n = np.array([i for i, _ in means])
    if len(n) == 0 or not np.array_equal(n, np.arange(1, len(n) + 1)):
        raise SystemExit(f"{path}: no complete list of chunks")
    total = n * np.array([v for _, v in means])
    return np.diff(total, prepend=0.0)


def main() -> None:
    base = per_chunk(sys.argv[1])
    print(f"{sys.argv[1]}: mean KLD {base.mean():.6f}, {len(base)} chunks")
    for path in sys.argv[2:]:
        x = per_chunk(path)
        if len(x) != len(base):
            raise SystemExit(f"{path}: {len(x)} chunks, not {len(base)}")
        pick = np.random.default_rng(20261225).integers(0, len(x), (10_000, len(x)))
        ratios = x[pick].mean(1) / base[pick].mean(1)
        lo, hi = np.percentile(ratios, [2.5, 97.5])
        print(
            f"{path}: mean KLD {x.mean():.6f}, ratio {x.mean() / base.mean():.4f} "
            f"[{lo:.4f}, {hi:.4f}], higher on {(x > base).sum()} of {len(x)} chunks"
        )


if __name__ == "__main__":
    main()
