"""Which functions of llama.cpp take the extra time after a long prompt? Reads what pi/m9-llama-profile.sh wrote.

    python harness/llama_profile.py [data/raw/m9v3-extras/llama-profile] [-n ROWS]

One run per case, sampled while it ran: a diagnosis for docs/writeup-1.md §9. Its totals are not speeds to quote.
Milliseconds per generated token and thread = samples / sampling rate / tokens / threads. A thread that waits
at a barrier by spinning is counted under that barrier.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASES = ("d0", "d2048", "d2048-fa-off")
FLASH = "ggml_compute_forward_flash_attn_ext_f16_one_chunk"
PARTS = {"attention": (FLASH, "ggml_vec_dot_f16_f32", "ggml_vec_dot_f32", "expf@@GLIBC_2.27"), "waiting": ("ggml_barrier",),
         "weights": ("ggml_gemv_q8_0_4x4_q8_0", "ggml_gemv_q4_0_4x4_q8_0")}


def per_token(x: dict) -> dict[str, float]:
    """Function -> ms per generated token and thread."""
    arg = {a: b for a, b in zip(x["cmd"], x["cmd"][1:])}
    if x["exit_code"] != 0 or not x["samples"]:
        raise ValueError("the profiled run failed")
    if x["lost"] > 0.01 * x["samples"]:
        raise ValueError(f"{x['lost']} samples lost of {x['samples']}")
    scale = 1000 / x["hz"] / int(arg["-n"]) / int(arg["-t"])
    out: dict[str, float] = {}
    for name, n in x["functions"].items():
        short = re.sub(r"\(.*", "", name).removesuffix(" [clone .constprop.0]")
        out[short] = out.get(short, 0.0) + n * scale
    return out


def read(where: Path) -> dict[str, dict[str, dict[str, float]]]:
    """Model -> case -> function -> ms."""
    out: dict[str, dict] = {}
    for p in sorted(where.glob("*.json")):
        m = re.fullmatch(r"(.+?)-(d\d+(?:-fa-off)?)", p.stem)
        out.setdefault(m[1], {})[m[2]] = per_token(json.loads(p.read_text(encoding="utf-8")))
    return out


def shares(cases: dict[str, dict[str, float]]) -> dict[str, float]:
    """Of the time that the long prompt adds per token (flash attention on), the share of every part, in percent."""
    a, b = cases["d0"], cases["d2048"]
    extra = sum(b.values()) - sum(a.values())
    return {part: 100 * sum(b.get(f, 0) - a.get(f, 0) for f in fs) / extra for part, fs in PARTS.items()}


def facts(where: Path) -> dict[str, float]:
    """For claims.toml: llama_prof/{attention,waiting,weights}/{min,max}, over the models."""
    each = [shares(c) for c in read(where).values()]
    return {f"llama_prof/{part}/{at}": pick(x[part] for x in each) for part in PARTS for at, pick in (("min", min), ("max", max))} if each else {}


def table(cases: dict[str, dict[str, float]], rows: int) -> list[str]:
    have = [c for c in CASES if c in cases]
    names = sorted({f for c in have for f in cases[c]}, key=lambda f: (-max(cases[c].get(f, 0) for c in have), f))
    L = ["| Function | " + " | ".join(have) + " |", "|---|" + "---|" * len(have)]
    L += [f"| {f} | " + " | ".join(f"{cases[c].get(f, 0):.1f}" for c in have) + " |" for f in names[:rows]]
    L.append("| other | " + " | ".join(f"{sum(cases[c].get(f, 0) for f in names[rows:]):.1f}" for c in have) + " |")
    return [*L, "| **all** | " + " | ".join(f"{sum(cases[c].values()):.1f}" for c in have) + " |"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("where", nargs="?", type=Path, default=ROOT / "data" / "raw" / "m9v3-extras" / "llama-profile")
    ap.add_argument("-n", type=int, default=10)
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    print("ms per generated token and thread\n")
    for model, cases in read(a.where).items():
        print(f"## {model}\n\n" + "\n".join(table(cases, a.n)))
        print("\nof the extra time after the long prompt: " + ", ".join(f"{k} {v:.1f} %" for k, v in shares(cases).items()) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
