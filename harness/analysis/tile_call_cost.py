"""What one micro-tile call costs outside its loop, from M7's window-1 sweep.

    python analysis/tile_call_cost.py

Fits, by least squares over the one-thread `pinfer gemm` runs of one tile shape
(both 1.7B feed-forward shapes, NC up to 128, KC 16 to 128):

    cycles per tile block = loop + call * calls + reload * reloads + strip / uses

calls and reloads are per block of the strip, and uses is how often a chunk of
tokens reuses a weight strip. Exploratory: the sweep wasn't made for this.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

LOG = Path(__file__).parents[2] / "data/raw/m7-window1/m7-window1-20261222T052622Z.log"
GHZ = 2.4


def fit(records: list[dict], ty: str, gm: int, pn: int) -> tuple[np.ndarray, float, int]:
    """(loop, call, reload, strip), the rms error in cycles, and the points."""
    rows, cycles = [], []
    for r in records:
        g, p, nc, kc = map(int, r["blocking"].split(","))
        if (r["ty"], g, p) != (ty, gm, pn) or nc > 128 or {r["rows"], r["cols"]} != {2048, 6144}:
            continue
        blocks = r["cols"] // 32
        chunks = -(-blocks // kc)
        ops = 2 * 32 * 4 * gm * 4 * pn
        rows.append([1, chunks / blocks, (chunks - 1) / blocks, 4 * pn / nc])
        cycles.append(GHZ * ops / r["avg_gop_s"])
    a, y = np.array(rows), np.array(cycles)
    x = np.linalg.lstsq(a, y, rcond=None)[0]
    return x, float(np.sqrt(np.mean((a @ x - y) ** 2))), len(y)


def main() -> None:
    lines = LOG.read_text(encoding="utf-8").splitlines()
    recs = [json.loads(s) for s in lines if s.startswith("{") and '"avg_gop_s"' in s]
    recs = [r for r in recs if r["n_threads"] == 1 and r["grid"] is None]
    print("format tile | loop | per call | per reload | per strip block | rms | n   (cycles)")
    for ty in ("Q8_0", "Q4_0"):
        for gm, pn in ((2, 1), (2, 2)):
            x, rms, n = fit(recs, ty, gm, pn)
            print(f"{ty}   {gm}x{pn}  | {x[0]:.1f} | {x[1]:.0f} | {x[2]:.0f} | {x[3]:.1f} | {rms:.1f} | {n}")


if __name__ == "__main__":
    main()
