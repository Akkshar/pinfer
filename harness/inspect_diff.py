"""Diff `pinfer inspect --json --arrays` against `gguf-dump --json --json-array`.

PLAN M2: the parser must agree with the reference implementation (the `gguf`
Python package) on every metadata key, value, type and file offset and on every
tensor's shape, storage type and offset.  Both tools print the same JSON
schema, so the comparison is a deep equality with a readable report.

    python harness/inspect_diff.py MODEL.gguf [MODEL2.gguf ...] [--pinfer PATH]
    python harness/inspect_diff.py --synthetic            # build a fixture, diff it

Exit status is 0 only if every file matches exactly.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def find_pinfer(explicit: str | None) -> Path:
    """Locate the pinfer binary: --pinfer, $PINFER_BIN, then target/{debug,release}."""
    cands = []
    if explicit:
        cands.append(Path(explicit))
    if os.environ.get("PINFER_BIN"):
        cands.append(Path(os.environ["PINFER_BIN"]))
    for profile in ("debug", "release"):
        for exe in ("pinfer", "pinfer.exe"):
            cands.append(ROOT / "target" / profile / exe)
    for c in cands:
        if c.is_file():
            return c
    raise FileNotFoundError("pinfer binary not found; run `cargo build -p pinfer-cli` or set PINFER_BIN")


def run_pinfer(pinfer: Path, gguf_path: Path) -> dict:
    out = subprocess.run(
        [str(pinfer), "inspect", str(gguf_path), "--json", "--arrays"],
        check=True,
        capture_output=True,
    ).stdout
    return json.loads(out)


def run_gguf_dump(gguf_path: Path) -> dict:
    out = subprocess.run(
        [sys.executable, "-m", "gguf.scripts.gguf_dump", "--json", "--json-array", str(gguf_path)],
        check=True,
        capture_output=True,
    ).stdout
    return json.loads(out)


def same(a, b) -> bool:
    """Exact equality, except that NaN equals NaN (JSON has no NaN; both sides print null)."""
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (math.isnan(a) and math.isnan(b))
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return a == b


def short(v, n: int = 80) -> str:
    s = json.dumps(v, ensure_ascii=False)
    return s if len(s) <= n else s[: n - 3] + "..."


def diff_file(pinfer: Path, path: Path, max_report: int = 20) -> list[str]:
    """Return a list of human-readable differences (empty = identical)."""
    ours = run_pinfer(pinfer, path)
    ref = run_gguf_dump(path)
    problems: list[str] = []

    def report(msg: str) -> None:
        problems.append(msg)

    if ours.get("endian") != ref.get("endian"):
        report(f"endian: pinfer={ours.get('endian')!r} gguf-dump={ref.get('endian')!r}")

    for section in ("metadata", "tensors"):
        a, b = ours.get(section, {}), ref.get(section, {})
        only_a = [k for k in a if k not in b]
        only_b = [k for k in b if k not in a]
        for k in only_a[:max_report]:
            report(f"{section}[{k!r}] only in pinfer")
        for k in only_b[:max_report]:
            report(f"{section}[{k!r}] only in gguf-dump")
        # Entry order matters too: both tools list entries in file order.
        if not only_a and not only_b and list(a) != list(b):
            report(f"{section}: same keys, different order")
        for k in a:
            if k not in b:
                continue
            if not same(a[k], b[k]):
                ea, eb = a[k], b[k]
                keys = sorted(set(ea) | set(eb))
                for f in keys:
                    if not same(ea.get(f), eb.get(f)):
                        report(f"{section}[{k!r}].{f}: pinfer={short(ea.get(f))} gguf-dump={short(eb.get(f))}")
    # Anything else at the top level (filename is expected to differ).
    for k in sorted((set(ours) | set(ref)) - {"endian", "metadata", "tensors", "filename"}):
        if not same(ours.get(k), ref.get(k)):
            report(f"{k}: pinfer={short(ours.get(k))} gguf-dump={short(ref.get(k))}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--pinfer", help="path to the pinfer binary")
    ap.add_argument("--synthetic", action="store_true", help="also diff a freshly written synthetic GGUF")
    args = ap.parse_args()

    pinfer = find_pinfer(args.pinfer)
    files = list(args.files)
    tmp = None
    if args.synthetic:
        from synth import write_synthetic

        tmp = tempfile.TemporaryDirectory()
        files.append(write_synthetic(Path(tmp.name) / "synthetic.gguf"))
    if not files:
        ap.error("give at least one GGUF file or --synthetic")

    failed = 0
    for f in files:
        problems = diff_file(pinfer, f)
        ours = run_pinfer(pinfer, f)
        n_meta, n_tens = len(ours["metadata"]), len(ours["tensors"])
        if problems:
            failed += 1
            print(f"DIFF  {f.name}: {len(problems)} difference(s)")
            for p in problems[:50]:
                print("   ", p)
        else:
            print(f"MATCH {f.name}: {n_meta} metadata entries, {n_tens} tensors, identical")
    if tmp:
        tmp.cleanup()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    raise SystemExit(main())
