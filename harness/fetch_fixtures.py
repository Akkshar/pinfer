"""Download the CI fixtures listed under [fixtures.*] in models/MODELS.toml.

    python harness/fetch_fixtures.py --dest fixtures [--optional] [NAME ...]

Each file lands in `DEST/NAME/FILE`, is checked against its size and sha256, and is
skipped if it is already there and correct. A wrong hash is an error (the file is
removed): fixtures are pinned, never "latest".
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

import golden


def fetch(url: str, dest: Path, size: int, sha256: str) -> None:
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "pinfer-harness"})
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
        while block := r.read(1 << 20):
            f.write(block)
    if part.stat().st_size != size:
        got = part.stat().st_size
        part.unlink()
        raise SystemExit(f"{url}: got {got} bytes, expected {size}")
    got_sha = golden.sha256_file(part)
    if got_sha != sha256:
        part.unlink()
        raise SystemExit(f"{url}: sha256 {got_sha} != {sha256}")
    part.replace(dest)


def fetch_all(dest: Path, names: list[str] | None = None, optional: bool = False) -> list[Path]:
    fixtures = golden.load_models_toml()["fixtures"]
    got = []
    for name, parts in fixtures.items():
        if names and name not in names:
            continue
        for key, e in parts.items():
            if e.get("optional") and not optional:
                continue
            path = dest / name / e["file"]
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and path.stat().st_size == e["size"] and golden.sha256_file(path) == e["sha256"]:
                print(f"ok      {name}/{e['file']}", file=sys.stderr)
            else:
                print(f"fetch   {name}/{e['file']} ({e['size'] / 1e6:.1f} MB)", file=sys.stderr)
                fetch(e["url"], path, e["size"], e["sha256"])
            got.append(path)
    return got


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--optional", action="store_true", help="also fetch files marked optional")
    ap.add_argument("names", nargs="*")
    a = ap.parse_args()
    fetch_all(a.dest, a.names, a.optional)
    return 0


if __name__ == "__main__":
    sys.exit(main())
