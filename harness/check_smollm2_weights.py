"""One-off check behind the SmolLM2 golden: the dequantised, un-permuted Q8_0
weights of the GGUF are the original Hugging Face weights (to Q8_0 rounding).

The golden for the SmolLM2 fixture runs Hugging Face on the GGUF's weights, so
a wrong q/k un-permutation would not be caught by the golden comparison alone
if the engine under test had the same mistake. This compares them with the
original bf16 checkpoint instead: per tensor, the relative RMS error must be
near Q8_0's (~1e-3) -- a wrong permutation gives ~1.

    python harness/check_smollm2_weights.py --gguf M.gguf --config config.json --original model.safetensors
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import reference


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--original", type=Path, required=True)
    ap.add_argument("--limit", type=float, default=0.02, help="max relative RMS error per tensor")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()

    from safetensors import safe_open

    cfg = json.loads(a.config.read_text())
    sd, arch = reference.gguf_state_dict(a.gguf, cfg["num_attention_heads"], cfg["num_key_value_heads"])
    rows = []
    with safe_open(a.original, framework="pt", device="cpu") as f:
        orig_keys = set(f.keys())
        for name, w in sd.items():
            key = name
            if key not in orig_keys:
                rows.append({"tensor": name, "error": "not in the original checkpoint"})
                continue
            o = f.get_tensor(key).float().numpy().astype(np.float64)
            g = w.numpy().astype(np.float64)
            rel = float(np.sqrt(((g - o) ** 2).sum() / (o**2).sum()))
            rows.append({"tensor": name, "rel_rms_error": rel})
    bad = [r for r in rows if "error" in r or r["rel_rms_error"] > a.limit]
    worst = max((r["rel_rms_error"] for r in rows if "rel_rms_error" in r), default=float("nan"))
    print(f"arch {arch}: {len(rows)} tensors compared, worst relative RMS error {worst:.2e}, limit {a.limit:g}")
    for r in bad:
        print("  BAD", r)
    if a.json:
        a.json.write_text(json.dumps({"arch": arch, "limit": a.limit, "worst": worst, "tensors": rows}, indent=1) + "\n")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
