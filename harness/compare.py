"""Compare two golden directories (`reference.py` vs `pinfer dump`), PLAN.md §4.6.

For every prompt present in both directories:

  logits   NMSE = sum((got - ref)^2) / sum(ref^2) per position, over the vocabulary;
           must be < 1e-6 at every position
  top-1    argmax of the logits must be identical at every position
  greedy   the greedy continuation must be identical, token for token; at a
           divergence the top-1 / top-2 logit gap of the reference is reported
           (a near-tie is the one benign cause; it is reported, not excused)
  decode   NMSE of the recorded top-k logits at each greedy step (up to a divergence)
  layers   NMSE of every residual-stream stage (embedding, each layer output,
           final norm) per prompt, as a diagnostic: it shows where an error starts

Exit status 1 if any check fails. `--report` writes the same as JSON.

    python harness/compare.py --ref golden/ref --got golden/ours --md report.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import golden


def row_nmse(ref: np.ndarray, got: np.ndarray) -> np.ndarray:
    """NMSE of each row of 2-D arrays, in float64, without materialising a float64 copy of everything."""
    out = np.empty(ref.shape[0])
    for i in range(ref.shape[0]):
        out[i] = golden.nmse(ref[i], got[i])
    return out


def top_margin(row: np.ndarray) -> float:
    """Largest minus second largest logit."""
    if row.shape[-1] < 2:
        return float("inf")
    part = np.partition(row, -2)[-2:]
    return float(part[1] - part[0])


def compare_prompt(ref: golden.Prompt, got: golden.Prompt, limit: float = golden.NMSE_LIMIT) -> dict:
    r: dict = {"id": ref.id, "failures": []}

    def fail(msg: str) -> None:
        r["failures"].append(msg)

    if not np.array_equal(ref.ids, got.ids):
        fail("prompt token ids differ")
        r["pass"] = False
        return r
    t = int(ref.ids.shape[0])
    r["n_tokens"] = t

    # logits ---------------------------------------------------------------
    if ref.logits.shape != got.logits.shape:
        fail(f"logits shape {got.logits.shape} != {ref.logits.shape}")
    else:
        if not np.isfinite(got.logits).all():
            fail("non-finite logits")
        n = row_nmse(ref.logits, got.logits)
        r["logits_bit_identical"] = bool(np.array_equal(ref.logits.view(np.uint32), got.logits.view(np.uint32)))
        r["logits_nmse_max"] = float(n.max())
        r["logits_nmse_mean"] = float(n.mean())
        r["logits_nmse_worst_position"] = int(n.argmax())
        bad = int((~(n < limit)).sum())
        r["logits_positions_over_limit"] = bad
        if bad:
            fail(f"{bad}/{t} positions have logits NMSE >= {limit:g} (max {n.max():.3e} at {int(n.argmax())})")
        a, b = ref.logits.argmax(axis=-1), got.logits.argmax(axis=-1)
        mism = np.nonzero(a != b)[0]
        r["top1_mismatches"] = int(mism.size)
        r["top1_min_ref_margin"] = float(min(top_margin(ref.logits[i]) for i in range(t)))
        if mism.size:
            r["top1_mismatch_positions"] = [int(i) for i in mism[:20]]
            r["top1_mismatch_ref_margins"] = [top_margin(ref.logits[i]) for i in mism[:20]]
            fail(f"top-1 differs at {mism.size}/{t} positions (first: {int(mism[0])})")

    # hidden states --------------------------------------------------------
    if ref.hidden is not None and got.hidden is not None:
        if ref.hidden.shape != got.hidden.shape:
            fail(f"hidden shape {got.hidden.shape} != {ref.hidden.shape}")
        else:
            r["hidden_bit_identical"] = bool(np.array_equal(ref.hidden.view(np.uint32), got.hidden.view(np.uint32)))
            stages = []
            for s in range(ref.hidden.shape[0]):
                n = row_nmse(ref.hidden[s], got.hidden[s])
                agg = float(golden.nmse(ref.hidden[s].ravel(), got.hidden[s].ravel()))
                stages.append({"stage": s, "nmse": agg, "nmse_max_position": float(n.max())})
            r["stages"] = stages
            if not np.isfinite(got.hidden).all():
                fail("non-finite hidden states")

    # greedy ---------------------------------------------------------------
    if ref.greedy_ids is not None:
        if got.greedy_ids is None:
            fail("no greedy continuation in the dump")
        else:
            n_new = int(ref.greedy_ids.shape[0])
            r["greedy_tokens"] = n_new
            if got.greedy_ids.shape != ref.greedy_ids.shape:
                fail(f"greedy length {got.greedy_ids.shape[0]} != {n_new}")
            else:
                diff = np.nonzero(ref.greedy_ids != got.greedy_ids)[0]
                if diff.size:
                    i = int(diff[0])
                    r["greedy_first_divergence"] = i
                    r["greedy_divergence_ref_margin"] = top_margin(ref.greedy_top_logits[i])
                    if got.greedy_top_logits is not None:
                        r["greedy_divergence_got_margin"] = top_margin(got.greedy_top_logits[i])
                    fail(
                        f"greedy continuation diverges at step {i}/{n_new} "
                        f"(ref top1-top2 gap {r['greedy_divergence_ref_margin']:.3e})"
                    )
                    upto = i
                else:
                    r["greedy_identical"] = True
                    upto = n_new
                if upto and got.greedy_top_logits is not None and got.greedy_top_logits.shape == ref.greedy_top_logits.shape:
                    n = row_nmse(ref.greedy_top_logits[:upto], got.greedy_top_logits[:upto])
                    r["decode_topk_nmse_max"] = float(n.max())
                    over = int((~(n < limit)).sum())
                    r["decode_steps_over_limit"] = over
                    if over:
                        fail(f"{over}/{upto} decode steps have top-k logits NMSE >= {limit:g} (max {n.max():.3e})")
    r["pass"] = not r["failures"]
    return r


def compare_dirs(ref_dir: Path, got_dir: Path, only: set[str] | None = None, limit: float = golden.NMSE_LIMIT) -> dict:
    ref_ids = golden.prompt_ids(ref_dir)
    got_ids = set(golden.prompt_ids(got_dir))
    results = []
    missing = []
    for pid in ref_ids:
        if only is not None and pid not in only:
            continue
        if pid not in got_ids:
            missing.append(pid)
            continue
        results.append(compare_prompt(golden.read_prompt(ref_dir, pid), golden.read_prompt(got_dir, pid), limit))
    stages = None
    for res in results:
        if "stages" in res:
            cur = [s["nmse"] for s in res["stages"]]
            stages = cur if stages is None else [max(a, b) for a, b in zip(stages, cur)]
    return {
        "limit": limit,
        "ref": str(ref_dir),
        "got": str(got_dir),
        "missing_prompts": missing,
        "prompts": results,
        "worst_stage_nmse": stages,
        "pass": bool(results) and not missing and all(x["pass"] for x in results),
    }


def render_md(rep: dict) -> str:
    lines = [f"# golden comparison (NMSE limit {rep['limit']:g})", "", f"ref `{rep['ref']}`  vs  got `{rep['got']}`", ""]
    lines += [
        "| prompt | tokens | logits NMSE max | top-1 mismatches | greedy | decode NMSE max | result |",
        "|---|---:|---:|---:|---|---:|---|",
    ]
    for p in rep["prompts"]:
        if "greedy_tokens" not in p:
            g = "-"
        elif p.get("greedy_identical"):
            g = f"{p['greedy_tokens']}/{p['greedy_tokens']} identical"
        else:
            g = f"diverges at {p.get('greedy_first_divergence')}/{p['greedy_tokens']}"
        lines.append(
            f"| {p['id']} | {p.get('n_tokens', '-')} | {p.get('logits_nmse_max', float('nan')):.2e} | "
            f"{p.get('top1_mismatches', '-')} | {g} | {p.get('decode_topk_nmse_max', float('nan')):.2e} | "
            f"{'pass' if p['pass'] else 'FAIL'} |"
        )
    for pid in rep["missing_prompts"]:
        lines.append(f"| {pid} | - | - | - | - | - | FAIL (missing in dump) |")
    if rep["worst_stage_nmse"]:
        lines += ["", "Residual-stream NMSE per stage, worst over prompts:", "", "| stage | NMSE |", "|---|---:|"]
        w = rep["worst_stage_nmse"]
        for s, v in enumerate(w):
            name = "embedding" if s == 0 else "final norm" if s == len(w) - 1 else f"layer {s}"
            lines.append(f"| {name} | {v:.2e} |")
    fails = [(p["id"], f) for p in rep["prompts"] for f in p["failures"]]
    if fails:
        lines += ["", "Failures:", ""] + [f"- {i}: {f}" for i, f in fails]
    lines += ["", f"**{'PASS' if rep['pass'] else 'FAIL'}**", ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", type=Path, required=True, help="golden directory from reference.py")
    ap.add_argument("--got", type=Path, required=True, help="directory from `pinfer dump`")
    ap.add_argument("--limit", type=float, default=golden.NMSE_LIMIT)
    ap.add_argument("--ids", help="only these prompt ids, comma separated")
    ap.add_argument("--report", type=Path, help="write the JSON report here")
    ap.add_argument("--md", type=Path, help="write the Markdown report here")
    a = ap.parse_args()
    rep = compare_dirs(a.ref, a.got, set(a.ids.split(",")) if a.ids else None, a.limit)
    md = render_md(rep)
    print(md)
    if a.report:
        a.report.write_text(json.dumps(rep, indent=2) + "\n")
    if a.md:
        a.md.write_text(md)
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
