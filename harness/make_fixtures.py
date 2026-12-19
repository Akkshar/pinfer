"""Build everything the golden tests need, into one directory (M3; used by CI).

    python harness/make_fixtures.py --dest fixtures

    DEST/qwen3-tokenizer/tokenizer.json
    DEST/smollm2-135m-q8_0/SmolLM2-135M-Q8_0.gguf, config.json, tokenizer.json
    DEST/smollm2-135m-q8_0/golden/     HF fp32 on the dequantised Q8_0 weights
    DEST/tiny-qwen3/model.gguf, golden/

`cargo test -p pinfer-model` then runs with PINFER_GOLDEN_DIR=DEST (one case per
sub-directory that has a golden/ and a .gguf). Downloads are pinned by sha256
in models/MODELS.toml; the golden files are cached by a key over their inputs,
so a warm DEST (CI cache) costs a few seconds.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import fetch_fixtures
import golden

HERE = Path(__file__).resolve().parent


def make_tiny(dest: Path) -> None:
    tok = dest / "qwen3-tokenizer" / "tokenizer.json"
    prompts = HERE / "prompts" / "m3-tiny.json"
    out = dest / "tiny-qwen3"
    key_inputs = [HERE / "make_tiny.py", HERE / "reference.py", HERE / "golden.py", prompts, tok]
    import reference

    key = golden.sha256_bytes(
        ("|".join(golden.sha256_file(p) for p in key_inputs) + "|" + repr(sorted(reference.versions().items()))).encode()
    )
    keyfile = out / "key.txt"
    if keyfile.exists() and keyfile.read_text().strip() == key and (out / "model.gguf").exists():
        print("tiny-qwen3: cached", file=sys.stderr)
        return
    subprocess.run([sys.executable, str(HERE / "make_tiny.py"), "--tokenizer", str(tok), "--out", str(out)], check=True)
    keyfile.write_text(key + "\n")


def make_smollm2(dest: Path) -> None:
    d = dest / "smollm2-135m-q8_0"
    subprocess.run(
        [
            sys.executable,
            str(HERE / "reference.py"),
            "--prompts", str(HERE / "prompts" / "m3-smollm2.json"),
            "--out", str(d / "golden"),
            "--gguf", str(d / "SmolLM2-135M-Q8_0.gguf"),
            "--hf-config", str(d / "config.json"),
            "--tokenizer", str(d / "tokenizer.json"),
            "--fixture", "smollm2-135m-q8_0",
        ],
        check=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", type=Path, required=True)
    a = ap.parse_args()
    a.dest.mkdir(parents=True, exist_ok=True)
    fetch_fixtures.fetch_all(a.dest)
    make_tiny(a.dest)
    make_smollm2(a.dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
