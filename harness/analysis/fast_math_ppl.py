"""Full-text perplexity of the fast-math engine (METHOD.md 6.4), from harness/fast_math_ppl.sh.

    python harness/analysis/fast_math_ppl.py <run dir> [--m8 <checkout with M8's results>] [--partial]

Uses M8's own reader, bootstrap, seed and margin (analysis/m8_quality.py on the
m8-quality branch), and stops unless they reproduce M8's published ratios first.
New engine: laptop, scalar build. Old engine and llama.cpp: M8's runs on the Pi.
--partial compares the chunks done so far; it is a check of the script, not a result.
"""

import argparse
import json
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("run", type=Path)
p.add_argument("--m8", type=Path, default=Path(__file__).resolve().parents[2])
p.add_argument("--partial", action="store_true")
a = p.parse_args()
sys.path.insert(0, str(a.m8 / "harness" / "analysis"))
import m8_quality as m8  # noqa: E402

published = (a.m8 / "data/derived/m8-quality/quality.md").read_text(encoding="utf-8")
ok = True
print("| model | against | PPL | new PPL | ratio | 95 % CI | within 0.995-1.005 | contains 1 |")
print("|---|---|---:|---:|---:|---|---|---|")
for q in m8.QUANTS:
    raw = a.m8 / "data/raw/m8-quality" / q
    llama, (llama_ppl, _) = m8.llama_chunks(raw / "ppl-llama.log")
    old, old_id, (old_ppl, _) = m8.pinfer_chunks(raw / "ppl-pinfer.tsv")
    e = m8.equivalence(old - llama)
    row = f"{e['ratio']:.5f} | {e['ci95'][0]:.5f}–{e['ci95'][1]:.5f}"
    if len(old) != m8.CHUNKS_PPL or row not in published:
        raise SystemExit(f"{q}: M8's published ratio isn't reproduced: {row}")
    f = a.run / f"ppl-{q}.tsv"
    if not f.exists():
        ok = False
        continue
    new, new_id, (new_ppl, _) = m8.pinfer_chunks(f)
    if {**new_id, "isa": ""} != {**old_id, "isa": ""}:
        raise SystemExit(f"{q}: different run identity\n{json.dumps(old_id)}\n{json.dumps(new_id)}")
    n = len(new)
    if n != m8.CHUNKS_PPL:
        ok = False
        if not a.partial:
            raise SystemExit(f"{q}: {n} of {m8.CHUNKS_PPL} chunks")
        print(f"{q}: PARTIAL, {n} chunks (the PPL columns don't cover the same text)")
    for name, base, ppl in (("llama.cpp", llama, llama_ppl), ("old engine", old, old_ppl)):
        e = m8.equivalence(new - base[:n])
        if name == "llama.cpp":
            ok &= e["pass"]
        print(f"| 1.7B {q} | {name} | {ppl:.4f} | {new_ppl:.4f} | {e['ratio']:.5f} | "
              f"{e['ci95'][0]:.5f}–{e['ci95'][1]:.5f} | {'yes' if e['pass'] else 'NO'} | {'yes' if e['ci_contains_1'] else 'no'} |")
print("PASS" if ok else "NOT PASSED OR NOT FINISHED")
sys.exit(not ok)
