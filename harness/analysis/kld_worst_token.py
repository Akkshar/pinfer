"""Which tokens a KLD against F16 comes from, read from saved KLD files.

    python harness/analysis/kld_worst_token.py F16.kld LLAMA.kld NAME=FILE.kld... [--chunks N]

Per file: mean KLD against F16, the ratio to llama.cpp's (gate G1), the worst
token, and the same ratio without the token that is worst in the last file.
Then the five likeliest next tokens at that place in every file. The files hold
16-bit log-probabilities, so a mean can differ from the logs' in the third digit.
"""

import struct
import sys

import numpy as np


def records(path: str, chunks: int):
    """Yields blocks of log-probabilities (tokens x vocabulary)."""
    with open(path, "rb") as f:
        if f.read(8) != b"_logits_":
            raise SystemExit(f"{path}: not a KLD file")
        n_ctx, n_vocab, n_chunk = struct.unpack("<Iii", f.read(12))
        if chunks > n_chunk:
            raise SystemExit(f"{path}: {n_chunk} chunks, not {chunks}")
        f.seek(4 * n_ctx * n_chunk, 1)
        width = 2 * ((n_vocab + 1) // 2) + 4
        left = chunks * (n_ctx - 1 - n_ctx // 2)
        while left:
            n = min(left, 17)
            raw = np.frombuffer(f.read(2 * n * width), "<u2").reshape(n, width)
            head = raw[:, :4].copy().view("<f4").astype(np.float64)
            yield raw[:, 4 : 4 + n_vocab] * head[:, :1] + head[:, 1:2]
            left -= n


def main() -> None:
    args = sys.argv[1:]
    chunks = 9
    if "--chunks" in args:
        i = args.index("--chunks")
        chunks = int(args[i + 1])
        del args[i : i + 2]
    files = {"f16": args[0], "llama": args[1]} | dict(a.split("=", 1) for a in args[2:])
    kld = {name: [] for name in files if name != "f16"}
    for block in zip(*(records(p, chunks) for p in files.values())):
        p = np.exp(block[0])
        for name, q in zip(kld, block[1:]):
            kld[name].append((p * (block[0] - q)).sum(1))
    kld = {name: np.concatenate(v) for name, v in kld.items()}
    at = int(np.argmax(list(kld.values())[-1]))
    rest = np.arange(len(kld["llama"])) != at
    print(f"{chunks} chunks, {len(rest)} tokens")
    for name, x in kld.items():
        worst = int(np.argmax(x))
        print(
            f"{name:10s} mean {x.mean():.6f}  G1 {x.mean() / kld['llama'].mean():.3f}  "
            f"worst token {worst}: {x[worst]:.3f}  at token {at}: {x[at]:.3f}  "
            f"G1 without token {at}: {x[rest].mean() / kld['llama'][rest].mean():.3f}"
        )
    print(f"likeliest next tokens at token {at} (id, probability)")
    for name, path in files.items():
        p = np.exp(np.concatenate(list(records(path, at // 255 + 1)))[at])
        print(f"{name:10s} " + "  ".join(f"{j} {p[j]:.3f}" for j in np.argsort(-p)[:5]))


if __name__ == "__main__":
    main()
