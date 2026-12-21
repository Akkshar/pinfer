"""Compare the log-probability records of two llama-perplexity-format KLD files.

    python harness/kld_cmp.py NEW SAVED [--chunks N]

The files may hold different numbers of chunks (SAVED is usually the 9-chunk
M4 file, NEW a 1-2 chunk run), so the header, which includes the evaluation
tokens, differs in length. This compares the evaluation tokens of the first N
chunks and then the record bytes of those chunks, and prints IDENTICAL or
DIFFERENT with the first differing chunk, record and u16 position.
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path


def header(f) -> tuple[int, int, int, bytes]:
    magic = f.read(8)
    if magic != b"_logits_":
        raise SystemExit(f"{f.name}: not a KLD file")
    n_ctx, n_vocab, n_chunk = struct.unpack("<Iii", f.read(12))
    toks = f.read(4 * n_ctx * n_chunk)
    return n_ctx, n_vocab, n_chunk, toks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("new", type=Path)
    ap.add_argument("saved", type=Path)
    ap.add_argument("--chunks", type=int)
    a = ap.parse_args()
    with open(a.new, "rb") as fa, open(a.saved, "rb") as fb:
        ca, va, na, ta = header(fa)
        cb, vb, nb, tb = header(fb)
        if (ca, va) != (cb, vb):
            print(f"DIFFERENT: n_ctx/n_vocab {ca}/{va} vs {cb}/{vb}")
            return 1
        n = min(na, nb) if a.chunks is None else a.chunks
        if n > min(na, nb):
            print(f"DIFFERENT: asked for {n} chunks, files hold {na} and {nb}")
            return 1
        if ta[: 4 * ca * n] != tb[: 4 * ca * n]:
            print("DIFFERENT: evaluation tokens")
            return 1
        nrec = ca - 1 - ca // 2
        chunk_bytes = nrec * (2 * ((va + 1) // 2) + 4) * 2
        for c in range(n):
            x, y = fa.read(chunk_bytes), fb.read(chunk_bytes)
            if len(x) != chunk_bytes or len(y) != chunk_bytes:
                print(f"DIFFERENT: chunk {c} is short ({len(x)}, {len(y)} of {chunk_bytes})")
                return 1
            if x != y:
                i = next(i for i in range(chunk_bytes) if x[i] != y[i])
                rec_bytes = chunk_bytes // nrec
                print(f"DIFFERENT: chunk {c}, record {i // rec_bytes}, byte {i % rec_bytes} of {rec_bytes}")
                return 1
        print(f"IDENTICAL: {n} chunk(s), {n * chunk_bytes} record bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
