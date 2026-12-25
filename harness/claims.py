"""Check every published number against the raw data (PLAN.md §4.6; the `claims` CI job).

    uv run python claims.py             the check
    uv run python claims.py --update    after new data: put the new values into claims.toml and the texts, and
                                        name the sentences whose claim wording changed. Run report.py first.

1. The generated files are exactly what report.py computes from data/raw.
2. Each [[claim]] in claims.toml: the fact it names, recomputed from data/raw,
   is within `tol` of `value`; `text` holds that value once, printed to the digit `tol` is half of (0.005: two
   decimals), and stands in every file of `files`, once; `words`, if given, is the claim wording the CI allows.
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


def printed(value: float, tol: float) -> str:
    """The value as the text shows it: to the digit that `tol` is half of, so 0.9 ± 0.005 is "0.90"."""
    digits = next((n for n in range(7) if 0.5 * 10.0**-n <= tol * 1.0001), 7)
    return f"{value:.{digits}f}"


def number(shown: str) -> re.Pattern:
    return re.compile(rf"(?<![\d.]){re.escape(shown)}(?!\d|\.\d)")


def update(root: Path = report.ROOT) -> list[str]:
    """New values into claims.toml and the texts it names. Returns what changed, and what a person has to rewrite.
    It never changes `words`: a sentence that says "faster" has to be read again before the check may pass."""
    path = root / "claims.toml"
    head, *blocks = path.read_text(encoding="utf-8").split("[[claim]]")
    facts, out = report.facts(report.gather(root)), []
    files: dict[str, str] = {}
    for i in range(len(blocks)):
        c = tomllib.loads("[[claim]]" + blocks[i])["claim"][0]
        got, who = facts.get(c["fact"]), f"claim {c['id']}"
        if not isinstance(got, (int, float)):
            out.append(f"REWRITE {who}: no fact {c['fact']!r} any more: {c['text']!r}")
            continue
        old, new = printed(c["value"], c["tol"]), printed(got, c["tol"])
        text, n = number(old).subn(new, c["text"])
        words = facts.get(c["fact"].replace("ratio/", "words/", 1))
        if "words" in c and words != c["words"]:  # left as they are, so the check fails until a person has done it
            out.append(f"REWRITE {who}: {c['words']!r} is now {words!r}: the sentence around {text!r}, then its words")
        if old == new:
            continue
        for f in c["files"]:
            files.setdefault(f, (root / f).read_text(encoding="utf-8"))
        if n != 1 or any(files[f].count(c["text"]) != 1 for f in c["files"]):
            out.append(f"REWRITE {who}: {old} is now {new}, but its text can't be replaced safely: {c['text']!r}")
            continue
        blocks[i] = re.sub(r"(?m)^value = .*$", f"value = {new}", blocks[i], count=1)
        for f in c["files"]:
            files[f] = files[f].replace(c["text"], text)
        # Another claim may quote the same words with a second number in them.
        blocks = [b.replace(f'text = "{c["text"]}"', f'text = "{text}"') for b in blocks]
        out.append(f"{who}: {old} -> {new} in {', '.join(c['files'])}")
    path.write_text("[[claim]]".join([head, *blocks]), encoding="utf-8", newline="\n")
    for f, text in files.items():
        (root / f).write_text(text, encoding="utf-8", newline="\n")
    return out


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
        if not abs(got - c["value"]) <= c["tol"] + 1e-9:
            errors.append(f"{who}: {c['fact']} is {got:.4f}, the claim says {c['value']} ± {c['tol']}")
        shown = printed(c["value"], c["tol"])
        half = 0.5 * 10.0 ** -len(shown.partition(".")[2])
        if c["tol"] > half * 1.0001:
            errors.append(f"{who}: tol {c['tol']} is more than half the last printed digit ({half:g})")
        if len(number(shown).findall(c["text"])) != 1:
            errors.append(f"{who}: its text does not hold the value {shown} (tol {c['tol']}) exactly once")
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
    ap.add_argument("--update", action="store_true")
    ap.add_argument("--root", type=Path, default=report.ROOT)
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    if a.update:
        print("\n".join(update(a.root)) or "every value is up to date")
    errors = check(a.root)
    for e in errors:
        print("FAIL", e)
    print(f"{len(errors)} problem(s)" if errors else "all claims hold")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
