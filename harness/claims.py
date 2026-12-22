"""Check every published number against the raw data (PLAN.md §4.6; the `claims` CI job).

    uv run python claims.py

1. The generated files are exactly what report.py computes from data/raw.
2. Each [[claim]] in claims.toml: the fact it names, recomputed from data/raw,
   is within `tol` of `value`; `text` holds that value and stands in every file
   of `files`, once; `tol` is at most half the last printed digit; `words`, if given, is the claim wording the CI allows.
3. The hand-written text of the files in [report].prose holds no measured
   number (one with a unit, ×, % or "times") and no comparison word (faster, twice,
   ...) that is not in a claim. That the sentence around a claim describes the
   right model and test is left to the reader.
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path

import report

MEASURED = re.compile(
    r"\d[\d,.]*[\s-]*(?:×(?! Cortex)|x\b|%|percent|per cent|times\b|tok|GB|GiB|GOP|MB|MiB|ms\b|µs|seconds|°C|degrees)"
    r"|\b(?:twice|half as|double|triple|faster|slower|beats|outperforms)\b",
    re.IGNORECASE,
)


def flat(s: str) -> str:
    return re.sub(r"\s+", " ", s)


def prose(root: Path, rel: str) -> str:
    """The file without its generated block, whitespace folded."""
    text = (root / rel).read_text(encoding="utf-8")
    if report.BEGIN in text:
        head, rest = text.split(report.BEGIN, 1)
        text = head + rest.split(report.END, 1)[1]
    return flat(text)


def check(root: Path = report.ROOT) -> list[str]:
    cfg = tomllib.loads((root / "claims.toml").read_text(encoding="utf-8"))
    d = report.gather(root)
    errors = [f"{p}: differs from what data/raw gives (run harness/report.py)" for p in report.stale(d, root)]
    facts = report.facts(d)
    claims = cfg.get("claim", [])
    for c in claims:
        who = f"claim {c['id']}"
        got = facts.get(c["fact"])
        if not isinstance(got, (int, float)):
            errors.append(f"{who}: no fact {c['fact']!r} in the raw data")
            continue
        if not abs(got - c["value"]) <= c["tol"]:
            errors.append(f"{who}: {c['fact']} is {got:.4f}, the claim says {c['value']} ± {c['tol']}")
        half = 0.5 * 10.0 ** -len(str(c["value"]).partition(".")[2])
        if c["tol"] > half * 1.0001:
            errors.append(f"{who}: tol {c['tol']} is more than half the last printed digit ({half:g})")
        if not re.search(rf"(?<![\d.]){re.escape(str(c['value']))}(?![\d]|\.\d)", c["text"]):
            errors.append(f"{who}: its text does not hold the value {c['value']}")
        if "words" in c and facts.get(c["fact"].replace("ratio/", "words/", 1)) != c["words"]:
            errors.append(f"{who}: the CI does not allow the words {c['words']!r}")
        for f in c["files"]:
            n = prose(root, f).count(flat(c["text"]))
            if n != 1:
                errors.append(f"{who}: text {'not found' if n == 0 else f'found {n} times'} in {f}: {c['text']!r}")
    for f in cfg["report"].get("prose", []):
        left = prose(root, f)
        for c in sorted(claims, key=lambda c: -len(c["text"])):
            if f in c["files"]:
                left = left.replace(flat(c["text"]), " ")
        errors += [f"{f}: {m.group(0)!r} is not covered by a claim" for m in MEASURED.finditer(left)]
    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=report.ROOT)
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    errors = check(a.root)
    for e in errors:
        print("FAIL", e)
    print(f"{len(errors)} problem(s)" if errors else "all claims hold")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
