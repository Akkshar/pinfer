"""Check every published number against the raw data (PLAN.md §4.6; the `claims` CI job).

    uv run python claims.py             the check
    uv run python claims.py --update    after new data: put the new values into claims.toml and the texts, and
                                        name the sentences whose claim wording changed. Run report.py first.

1. The generated files are exactly what report.py computes from data/raw.
2. Each [[claim]] in claims.toml: the fact it names, recomputed from data/raw,
   is within `tol` of `value`; `text` holds that value once, printed to the digit `tol` is half of (0.005: two
   decimals), and stands in every file of `files`, once; `words`, if given, is the claim wording the CI allows.
3. The files in [report].sources name the report's campaigns and no others, and every sentence
   in m9_results.expectations(), a comparison written without a number, is still true.
4. The hand-written text of the files in [report].prose holds no measured
   number (one with a unit, ×, % or "times") and no comparison word (faster, twice,
   ...) that is not in a claim. That the sentence around a claim describes the
   right model and test is left to the reader.
"""

from __future__ import annotations

import argparse
import json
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
# Facts about the engine before the one on main. Once the README's table shows main's (METHOD.md §13), its text may not use them.
BEFORE_MAIN = ("ratio/", "rss_ratio/", "tok_s/", "ceiling_pct/", "best_t/", "lost_at_4/", "extra_ms/", "fa_ratio/pinfer", "fa_tok_s/pinfer", "pieces_lead/table")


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
    """The number standing alone: "4" is not in "Q4_0", "T4" or "4.5"."""
    return re.compile(rf"(?<![\w.]){re.escape(shown)}(?!\w|\.\d)")


def update(root: Path = report.ROOT) -> list[str]:
    """New values into claims.toml and the texts it names. Returns what changed, and what a person has to rewrite.
    It never changes `words`: a sentence that says "faster" has to be read again before the check may pass.
    Numbers are replaced by their place in the file, so claims whose texts overlap stay right together."""
    path = root / "claims.toml"
    head, *blocks = path.read_text(encoding="utf-8").split("[[claim]]")
    facts, out = report.facts(report.gather(root)), []
    files: dict[str, str] = {}
    edits: dict[str, dict[tuple[int, int], str]] = {}  # file -> place of a number -> its new text
    texts: dict[int, list[tuple[str, int, int]]] = {}  # claim -> its text's places
    changed: dict[int, tuple[dict, str, str]] = {}
    for i, block in enumerate(blocks):
        c = tomllib.loads("[[claim]]" + block)["claim"][0]
        got, who = facts.get(c["fact"]), f"claim {c['id']}"
        if not isinstance(got, (int, float)):
            out.append(f"REWRITE {who}: no fact {c['fact']!r} any more: {c['text']!r}")
            continue
        words = facts.get(words_fact(c["fact"]))
        if "words" in c and words != c["words"]:
            out.append(f"REWRITE {who}: {c['words']!r} is now {words!r}: the sentence around it in {', '.join(c['files'])}, then its words")
        old, new = printed(c["value"], c["tol"]), printed(got, c["tol"])
        for f in c["files"]:
            files.setdefault(f, (root / f).read_text(encoding="utf-8"))
        here = [m.span() for m in number(old).finditer(c["text"])]
        if len(here) != 1 or any(files[f].count(c["text"]) != 1 for f in c["files"]) or block.count(f"text = {quoted(c['text'])}\n") != 1:
            if old != new:
                out.append(f"REWRITE {who}: {old} is now {new}, but its text can't be replaced safely: {c['text']!r}")
            continue
        texts[i] = [(f, at, at + len(c["text"])) for f in c["files"] for at in [files[f].index(c["text"])]]
        if old != new:
            for f, at, _ in texts[i]:
                edits.setdefault(f, {})[at + here[0][0], at + here[0][1]] = new
            changed[i] = c, old, new

    def rewritten(f: str, a: int, b: int) -> str:
        text = files[f]
        for (x, y), new in sorted(edits.get(f, {}).items(), reverse=True):
            if a <= x and y <= b:
                text = text[:x] + new + text[y:]
                b += len(new) - (y - x)
        return text[a:b]

    for i, places in texts.items():
        c = tomllib.loads("[[claim]]" + blocks[i])["claim"][0]
        blocks[i] = blocks[i].replace(f"text = {quoted(c['text'])}\n", f"text = {quoted(rewritten(*places[0]))}\n")
        if i in changed:
            c, old, new = changed[i]
            blocks[i] = re.sub(r"(?m)^value = .*$", f"value = {new}", blocks[i], count=1)
            out.append(f"claim {c['id']}: {old} -> {new} in {', '.join(c['files'])}")
    path.write_text("[[claim]]".join([head, *blocks]), encoding="utf-8", newline="\n")
    for f in edits:
        (root / f).write_text(rewritten(f, 0, len(files[f])), encoding="utf-8", newline="\n")
    return out


def quoted(s: str) -> str:
    """As a TOML basic string."""
    return json.dumps(s, ensure_ascii=False)


def words_fact(fact: str) -> str:
    return fact.replace("rss_ratio/", "rss_words/", 1) if fact.startswith("rss_") else fact.replace("ratio/", "words/", 1)


def sentences(root: Path, cfg: dict, d: report.Data) -> list[str]:
    """What the write-up says without a number: its campaigns, and the comparisons that m9_results.py tests."""
    import m9_results
    import v4_generation

    rep = cfg["report"]
    v4g = {p.name for t in v4_generation.PARTS for p in v4_generation.folders(root, t)} if rep.get("v4g") else set()
    errors, names = [], rep["campaigns"] + ([rep["fa_test"]] if rep.get("fa_test") else []) + list(rep.get("fa_short", {}).values())
    for f in cfg["report"].get("sources", []):
        text = prose(root, f)
        for want in [f"results campaign {cfg['report'].get('version', 'v1')} ", *(f"`{n}`" for n in names)]:
            if want not in text:
                errors.append(f"{f}: does not name its source {want.strip()!r}")
        for n in sorted(set(re.findall(r"`(results-v[\w-]+)`", text)) - set(names) - set(rep.get("v4p", [])) - v4g):
            errors.append(f"{f}: names `{n}`, which is not in [report].campaigns, fa_test, v4p or v4g")
        errors += [f"no longer true: {s} ({numbers})" for s, holds, numbers in m9_results.expectations(d) if not holds]
    return errors


def check(root: Path = report.ROOT) -> list[str]:
    cfg = tomllib.loads((root / "claims.toml").read_text(encoding="utf-8"))
    d = report.gather(root)
    errors = [f"{p}: differs from what data/raw gives (run harness/report.py)" for p in report.stale(d, root)]
    errors += sentences(root, cfg, d)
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
        if abs(float(shown) - c["value"]) > 1e-9:
            errors.append(f"{who}: the value {c['value']} has more digits than its text shows ({shown})")
        half = 0.5 * 10.0 ** -len(shown.partition(".")[2])
        if c["tol"] > half * 1.0001:
            errors.append(f"{who}: tol {c['tol']} is more than half the last printed digit ({half:g})")
        if len(number(shown).findall(c["text"])) != 1:
            errors.append(f"{who}: its text does not hold the value {shown} (tol {c['tol']}) exactly once")
        if "words" in c and facts.get(words_fact(c["fact"])) != c["words"]:
            errors.append(f"{who}: the CI does not allow the words {c['words']!r}")
        if "README.md" in c["files"] and c["fact"].startswith(BEFORE_MAIN) and report.main_engine(d):
            errors.append(f"{who}: the README's table shows the engine on main, but {c['fact']} is the engine before it")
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
